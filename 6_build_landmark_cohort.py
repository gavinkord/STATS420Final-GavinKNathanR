"""
Now let's build the cohort for a pre-approval window of k hours (L = t0 - k)
We say 'landmark' because we're establishing a boundary (i.e., pre-approval cutoff windows)

We use a landmark before approval so baseline covariates (Z) are measured strictly
before treatment can happen, keeping post-cart steps (mediators) out of Z
- i.e., if someone carted very early and then had browsing/marketing history (covariates), those
  covariates are downstream consequences of carting and would muddy the effects

Cart/checkout activity is measured in [L, t0), and 30-day orders are measured after t0

Rules:
- eligible population: 1st web approval at t0, >= 30 days of follow-up & at least one event before t0
- drop units whose 1st cart/checkout happened before L (b/c they're already treated before the window)
- keep units with no events before L, with zero counts and no_base_history = 1

NOTE - run from the project root folder (put quotes around the path if it has spaces/parentheses)
     Running with no arguments defaults to the 1-hour landmark; pass 0.5 or 2 for the other windows:
- 1-hour landmark:      python code/6_build_landmark_cohort.py
- 30-minute landmark:   python code/6_build_landmark_cohort.py 0.5
- 2-hour landmark:      python code/6_build_landmark_cohort.py 2

"""

from pathlib import Path
import sys
import time
import duckdb

t0_start = time.perf_counter()

LANDMARK_HOURS = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
LANDMARK_SEC = LANDMARK_HOURS * 3600.0

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent if HERE.name == "code" else HERE
PARQUET_PATH = PROJECT_ROOT / "data" / "cleaned_events.parquet"
tag = f"{LANDMARK_HOURS:g}h".replace(".", "p")
OUT_PATH = PROJECT_ROOT / "data" / f"cohort_landmark_{tag}.parquet"

CART = "('add_to_cart', 'begin_checkout')"
ORDER = "('place_order_web', 'place_order_phone')"
# both spellings, in case the log and the definitions table differ
CATALOG = "('catalog_(mail)', 'catalog_mail')"
AFFILIATE = "('pre-application_(3rd_party_affiliates)', 'pre_application_3rd_party_affiliates')"

con = duckdb.connect()
con.execute("SET TimeZone = 'UTC'")  # approval month/hour/weekday in UTC

sql = f"""
COPY (
    WITH events AS (
        SELECT customer_id, account_id, event_name,
               EPOCH(CAST(event_timestamp AS TIMESTAMP)) AS ev_ep
        FROM read_parquet('{PARQUET_PATH.as_posix()}')
    ),
    bounds AS (
        SELECT MAX(ev_ep) AS global_max_ep FROM events
    ),
    approved AS (
        SELECT customer_id, account_id, MIN(ev_ep) AS t0_ep
        FROM events
        WHERE event_name = 'application_web_approved'
        GROUP BY customer_id, account_id
    ),
    eligible AS (
        SELECT a.customer_id, a.account_id, a.t0_ep,
               a.t0_ep - {LANDMARK_SEC} AS l_ep
        FROM approved a CROSS JOIN bounds b
        WHERE b.global_max_ep - a.t0_ep >= 30 * 86400
    ),
    joined AS (
        SELECT el.customer_id, el.account_id, el.t0_ep, el.l_ep,
               e.event_name, e.ev_ep,
               (e.ev_ep < el.l_ep) AS is_base,
               (e.ev_ep < el.t0_ep) AS is_pre_t0
        FROM eligible el
        INNER JOIN events e
            ON el.customer_id = e.customer_id AND el.account_id = e.account_id
    ),
    unit AS (
        SELECT
            customer_id, account_id,
            MAX(t0_ep) AS t0_ep,
            MAX(l_ep) AS l_ep,
            COUNT(CASE WHEN is_pre_t0 THEN 1 END) AS n_pre_t0_events,
            MIN(CASE WHEN is_pre_t0 AND event_name IN {CART} THEN ev_ep END) AS first_cart_ep,

            -- Baseline covariates: events strictly before the landmark L
            MIN(CASE WHEN is_base THEN ev_ep END) AS first_base_ep,
            MAX(CASE WHEN is_base THEN ev_ep END) AS last_base_ep,
            COUNT(CASE WHEN is_base THEN 1 END) AS base_total_n,
            COUNT(CASE WHEN is_base AND event_name = 'browse_products' THEN 1 END) AS base_browse_n,
            COUNT(CASE WHEN is_base AND event_name = 'view_cart' THEN 1 END) AS base_view_cart_n,
            COUNT(CASE WHEN is_base AND event_name = 'application_web_view' THEN 1 END) AS base_app_view_n,
            COUNT(CASE WHEN is_base AND event_name = 'application_web_submit' THEN 1 END) AS base_app_submit_n,
            COUNT(CASE WHEN is_base AND event_name = 'application_web_declined' THEN 1 END) AS base_app_declined_n,
            COUNT(CASE WHEN is_base AND event_name = 'promotion_created' THEN 1 END) AS base_promo_n,
            COUNT(CASE WHEN is_base AND event_name = 'campaign_click' THEN 1 END) AS base_campaign_click_n,
            COUNT(CASE WHEN is_base AND event_name = 'campaignemail_clicked' THEN 1 END) AS base_email_click_n,
            COUNT(CASE WHEN is_base AND event_name IN {CATALOG} THEN 1 END) AS base_catalog_mail_n,
            COUNT(CASE WHEN is_base AND event_name IN {AFFILIATE} THEN 1 END) AS base_affiliate_n,
            COUNT(CASE WHEN is_base AND event_name = 'account_activitation' THEN 1 END) AS base_activation_n,
            COUNT(CASE WHEN is_base AND event_name IN {ORDER} THEN 1 END) AS base_prior_order_n,

            -- Outcomes: strictly after t0
            MIN(CASE WHEN ev_ep > t0_ep AND event_name IN {ORDER} THEN ev_ep END) AS first_order_ep,
            MIN(CASE WHEN ev_ep > t0_ep AND event_name = 'order_shipped' THEN ev_ep END) AS first_ship_ep
        FROM joined
        GROUP BY customer_id, account_id
    )
    SELECT
        customer_id,
        account_id,
        TO_TIMESTAMP(t0_ep) AS t0_ts,
        STRFTIME(TO_TIMESTAMP(t0_ep), '%Y-%m') AS approval_ym,
        EXTRACT(HOUR FROM TO_TIMESTAMP(t0_ep)) AS approval_hour,
        EXTRACT(DOW FROM TO_TIMESTAMP(t0_ep)) AS approval_dow,
        {LANDMARK_HOURS} AS landmark_hours,

        -- Treatment: first cart/checkout falls in [L, t0)
        CASE WHEN first_cart_ep IS NOT NULL THEN 1 ELSE 0 END AS treat_cart_window,
        (t0_ep - first_cart_ep) / 60.0 AS mins_cart_to_t0,

        CASE WHEN base_total_n = 0 THEN 1 ELSE 0 END AS no_base_history,
        base_total_n, base_browse_n, base_view_cart_n,
        base_app_view_n, base_app_submit_n, base_app_declined_n,
        base_promo_n, base_campaign_click_n, base_email_click_n,
        base_catalog_mail_n, base_affiliate_n, base_activation_n, base_prior_order_n,
        COALESCE((l_ep - first_base_ep) / 3600.0, 0.0) AS base_history_hours,
        COALESCE((l_ep - last_base_ep) / 60.0, 0.0) AS base_mins_last_to_L,

        CASE WHEN first_order_ep IS NOT NULL AND first_order_ep - t0_ep <= 14 * 86400 THEN 1 ELSE 0 END AS y_order_14d,
        CASE WHEN first_order_ep IS NOT NULL AND first_order_ep - t0_ep <= 30 * 86400 THEN 1 ELSE 0 END AS y_order_30d,
        CASE WHEN first_ship_ep IS NOT NULL AND first_ship_ep - t0_ep <= 30 * 86400 THEN 1 ELSE 0 END AS y_ship_30d
    FROM unit
    WHERE n_pre_t0_events > 0                                   -- same population as original cohort
      AND (first_cart_ep IS NULL OR first_cart_ep >= l_ep)      -- drop units already treated before L
) TO '{OUT_PATH.as_posix()}' (FORMAT PARQUET);
"""

# count of units dropped as "already treated before L" (for the report)
dropped_sql = f"""
    WITH events AS (
        SELECT customer_id, account_id, event_name,
               EPOCH(CAST(event_timestamp AS TIMESTAMP)) AS ev_ep
        FROM read_parquet('{PARQUET_PATH.as_posix()}')
    ),
    bounds AS (SELECT MAX(ev_ep) AS m FROM events),
    approved AS (
        SELECT customer_id, account_id, MIN(ev_ep) AS t0_ep
        FROM events WHERE event_name = 'application_web_approved'
        GROUP BY 1, 2
    ),
    eligible AS (
        SELECT a.* FROM approved a CROSS JOIN bounds b WHERE b.m - a.t0_ep >= 30 * 86400
    ),
    fc AS (
        SELECT el.customer_id, el.account_id, el.t0_ep,
               MIN(CASE WHEN e.event_name IN {CART} AND e.ev_ep < el.t0_ep THEN e.ev_ep END) AS first_cart_ep
        FROM eligible el JOIN events e USING (customer_id, account_id)
        GROUP BY 1, 2, 3
    )
    SELECT COUNT(*) AS n_dropped_already_treated
    FROM fc
    WHERE first_cart_ep < t0_ep - {LANDMARK_SEC};
"""

con.execute(sql)
n_dropped = con.execute(dropped_sql).fetchone()[0]

summary = con.execute(f"""
    SELECT
        COUNT(*) AS n_cohort,
        SUM(treat_cart_window) AS n_treated,
        ROUND(AVG(treat_cart_window), 4) AS treat_rate,
        ROUND(AVG(CASE WHEN treat_cart_window = 1 THEN y_order_30d END), 4) AS order_rate_treated,
        ROUND(AVG(CASE WHEN treat_cart_window = 0 THEN y_order_30d END), 4) AS order_rate_control,
        ROUND(AVG(CASE WHEN treat_cart_window = 1 THEN y_order_30d END)
            - AVG(CASE WHEN treat_cart_window = 0 THEN y_order_30d END), 6) AS raw_diff_order_30d,
        ROUND(AVG(CASE WHEN treat_cart_window = 1 THEN no_base_history END), 4) AS no_history_share_treated,
        ROUND(AVG(CASE WHEN treat_cart_window = 0 THEN no_base_history END), 4) AS no_history_share_control
    FROM read_parquet('{OUT_PATH.as_posix()}');
""").fetchdf()

print(f"landmark_hours: {LANDMARK_HOURS}")
print(f"saved: {OUT_PATH}")
print(f"n_dropped_already_treated (first cart before L): {n_dropped:,}")
for col in summary.columns:
    print(f"{col}: {summary.iloc[0][col]}")
print(f"elapsed_sec: {round(time.perf_counter() - t0_start, 2)}")
