#purpose: additional high level checks
# we want to be sure  we're 100% confident in our data so we don't have to go back and rerun later
from pathlib import Path
import time
import duckdb

t0_start = time.perf_counter()

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent if HERE.name == "code" else HERE
PARQUET_PATH = PROJECT_ROOT / "data" / "cleaned_events.parquet"

con = duckdb.connect()

sql = f"""
WITH events AS (
    SELECT
        customer_id,
        account_id,
        event_name,
        CAST(event_timestamp AS TIMESTAMP) AS event_ts
    FROM read_parquet('{PARQUET_PATH.as_posix()}')
),
bounds AS (
    SELECT
        MIN(event_ts) AS global_min_ts,
        MAX(event_ts) AS global_max_ts
    FROM events
),
approved AS (
    SELECT
        customer_id,
        account_id,
        MIN(event_ts) AS t0_ts,
        COUNT(*) AS n_approved
    FROM events
    WHERE event_name = 'application_web_approved'
    GROUP BY customer_id, account_id
),
joined AS (
    SELECT
        a.customer_id,
        a.account_id,
        a.t0_ts,
        a.n_approved,
        e.event_name,
        e.event_ts
    FROM approved a
    INNER JOIN events e
        ON a.customer_id = e.customer_id
       AND a.account_id = e.account_id
),
unit_agg AS (
    SELECT
        customer_id,
        account_id,
        MAX(t0_ts) AS t0_ts,
        MAX(n_approved) AS n_approved,
        MAX(CASE WHEN event_ts < t0_ts AND event_name IN ('add_to_cart', 'begin_checkout') THEN 1 ELSE 0 END) AS has_pre_cart,
        COUNT(CASE WHEN event_ts < t0_ts AND event_name = 'browse_products' THEN 1 END) AS pre_browse_n,
        COUNT(CASE WHEN event_ts < t0_ts AND event_name = 'promotion_created' THEN 1 END) AS pre_promo_n,
        MIN(CASE WHEN event_ts < t0_ts THEN event_ts END) AS first_pre_ts,
        MIN(CASE WHEN event_ts > t0_ts AND event_name IN ('place_order_web', 'place_order_phone') THEN event_ts END) AS first_order_ts,
        MIN(CASE WHEN event_ts > t0_ts AND event_name = 'order_shipped' THEN event_ts END) AS first_ship_ts
    FROM joined
    GROUP BY customer_id, account_id
)
SELECT
    ROUND(EXTRACT(EPOCH FROM (CURRENT_TIMESTAMP - CURRENT_TIMESTAMP)) + {time.perf_counter() - t0_start}, 2) AS prep_sec,
    (SELECT global_min_ts FROM bounds) AS global_min_ts,
    (SELECT global_max_ts FROM bounds) AS global_max_ts,
    COUNT(*) AS total_approved_pairs,
    COUNT(DISTINCT account_id) AS distinct_account_ids,
    ROUND(AVG(CASE WHEN n_approved > 1 THEN 1.0 ELSE 0.0 END), 6) AS share_multi_approved,
    ROUND(AVG(CASE WHEN first_pre_ts IS NULL THEN 1.0 ELSE 0.0 END), 6) AS share_zero_pre_events,
    ROUND(AVG(has_pre_cart), 6) AS treat_rate_pre_cart,
    ROUND(AVG(CASE WHEN first_order_ts IS NOT NULL
                   AND EPOCH(first_order_ts) - EPOCH(t0_ts) <= 14 * 86400 THEN 1.0 ELSE 0.0 END), 6) AS order_14d_rate,
    ROUND(AVG(CASE WHEN first_order_ts IS NOT NULL
                   AND EPOCH(first_order_ts) - EPOCH(t0_ts) <= 30 * 86400 THEN 1.0 ELSE 0.0 END), 6) AS order_30d_rate,
    ROUND(AVG(CASE WHEN first_ship_ts IS NOT NULL
                   AND EPOCH(first_ship_ts) - EPOCH(t0_ts) <= 30 * 86400 THEN 1.0 ELSE 0.0 END), 6) AS ship_30d_rate,
    ROUND(AVG(CASE WHEN EPOCH((SELECT global_max_ts FROM bounds)) - EPOCH(t0_ts) < 30 * 86400
                   THEN 1.0 ELSE 0.0 END), 6) AS share_censored_30d
FROM unit_agg;
"""

res = con.execute(sql).fetchdf()
elapsed = round(time.perf_counter() - t0_start, 2)
print(f"elapsed_sec: {elapsed}")
for col in res.columns:
    if col != "prep_sec":
        print(f"{col}: {res.iloc[0][col]}")