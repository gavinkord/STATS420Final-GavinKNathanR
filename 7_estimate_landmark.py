"""
Runs the main estimation pipeline on a landmark cohort (1h, 0.5h, or 2h)

Covariate sets (all measured before landmark L, so none descend from X):
  "full"    : baseline behavior + channel + timing + calendar (main analysis)
  "minimal" : marketing/channel + prior orders only (robustness check)

Estimators: unadjusted gap, regression (G-computation), Hajek IPW, AIPW,
trimmed AIPW, and 5-fold cross-fitted AIPW (DML) for ATE and ETT
Customer-clustered influence-function standard errors are computed for AIPW/DML

Files (run from the project root folder; see file 6 for more specific instructions for running):
    python code/7_estimate_landmark.py          -> 1-hour landmark cohort
    python code/7_estimate_landmark.py 0.5      -> 30-minute landmark cohort
    python code/7_estimate_landmark.py 2        -> 2-hour landmark cohort
"""
from pathlib import Path
import sys
import time
import duckdb
import numpy as np
import pandas as pd

t0_start = time.perf_counter()

LANDMARK_HOURS = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
tag = f"{LANDMARK_HOURS:g}h".replace(".", "p")

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent if HERE.name == "code" else HERE
COHORT_PATH = PROJECT_ROOT / "data" / f"cohort_landmark_{tag}.parquet"
OUT_DIR = PROJECT_ROOT / "results"

N_FOLDS = 5
TRIM = (0.01, 0.99)

FULL_NUMERIC = [
    "log_base_events", "log_base_browse", "log_base_view_cart", "log_base_app_view",
    "log_base_history_hrs", "log_base_mins_to_L",
    "no_base_history",
    "any_app_submit", "any_app_declined", "any_promo", "any_campaign_click",
    "any_email_click", "any_catalog_mail", "any_affiliate", "any_activation", "any_prior_order",
]
MINIMAL_NUMERIC = [
    "any_promo", "any_campaign_click", "any_email_click", "any_catalog_mail",
    "any_affiliate", "any_prior_order",
]
CATEGORICAL = ["approval_ym", "approval_hour", "approval_dow"]


# ---------------------------------------------------------------- data
def load_df(path: Path) -> pd.DataFrame:
    con = duckdb.connect()
    return con.execute(f"""
        SELECT
            customer_id,
            treat_cart_window AS A,
            y_order_30d AS Y,
            LN(1.0 + base_total_n) AS log_base_events,
            LN(1.0 + base_browse_n) AS log_base_browse,
            LN(1.0 + base_view_cart_n) AS log_base_view_cart,
            LN(1.0 + base_app_view_n) AS log_base_app_view,
            LN(1.0 + base_history_hours) AS log_base_history_hrs,
            LN(1.0 + base_mins_last_to_L) AS log_base_mins_to_L,
            CAST(no_base_history AS DOUBLE) AS no_base_history,
            CASE WHEN base_app_submit_n > 0 THEN 1.0 ELSE 0.0 END AS any_app_submit,
            CASE WHEN base_app_declined_n > 0 THEN 1.0 ELSE 0.0 END AS any_app_declined,
            CASE WHEN base_promo_n > 0 THEN 1.0 ELSE 0.0 END AS any_promo,
            CASE WHEN base_campaign_click_n > 0 THEN 1.0 ELSE 0.0 END AS any_campaign_click,
            CASE WHEN base_email_click_n > 0 THEN 1.0 ELSE 0.0 END AS any_email_click,
            CASE WHEN base_catalog_mail_n > 0 THEN 1.0 ELSE 0.0 END AS any_catalog_mail,
            CASE WHEN base_affiliate_n > 0 THEN 1.0 ELSE 0.0 END AS any_affiliate,
            CASE WHEN base_activation_n > 0 THEN 1.0 ELSE 0.0 END AS any_activation,
            CASE WHEN base_prior_order_n > 0 THEN 1.0 ELSE 0.0 END AS any_prior_order,
            approval_ym,
            CAST(approval_hour AS VARCHAR) AS approval_hour,
            CAST(approval_dow AS VARCHAR) AS approval_dow
        FROM read_parquet('{path.as_posix()}');
    """).fetchdf()


def design_matrix(df: pd.DataFrame, numeric_cols: list) -> np.ndarray:
    """Standardized covariates + dummies for calendar variables + intercept."""
    dummies = pd.get_dummies(df[CATEGORICAL], drop_first=True, dtype=float)
    X_raw = pd.concat([df[numeric_cols], dummies], axis=1).to_numpy(dtype=np.float64)
    sd = X_raw.std(axis=0)
    keep = sd > 1e-12 # drop constant columns
    X_raw, sd = X_raw[:, keep], sd[keep]
    X = (X_raw - X_raw.mean(axis=0)) / sd
    return np.column_stack([np.ones(len(df)), X])


# ---------------------------------------------------------------- models
def fit_logit(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, max_iter: int = 30) -> np.ndarray:
    """L2-regularized logistic regression via IRLS (same method as the original scripts)."""
    beta = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], l2)
    pen[0] = 0.0
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
        w = np.maximum(p * (1 - p), 1e-9)
        grad = X.T @ (y - p) - pen * beta
        hess = (X * w[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-7:
            break
    return beta


def predict(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return np.clip(1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30))), 1e-6, 1 - 1e-6)


def fit_nuisances(X_fit, A_fit, Y_fit, X_pred):
    """Propensity e(Z) and outcome regressions mu1(Z), mu0(Z)."""
    e = predict(X_pred, fit_logit(X_fit, A_fit, l2=1e-3))
    mu1 = predict(X_pred, fit_logit(X_fit[A_fit == 1], Y_fit[A_fit == 1]))
    mu0 = predict(X_pred, fit_logit(X_fit[A_fit == 0], Y_fit[A_fit == 0]))
    return e, mu1, mu0


# ---------------------------------------------------------------- estimators
def aipw_scores(A, Y, e, mu1, mu0):
    """Per-unit AIPW scores for E[Y(1)], E[Y(0)] (ATE) and the ATT numerator."""
    phi1 = mu1 + A / e * (Y - mu1)
    phi0 = mu0 + (1 - A) / (1 - e) * (Y - mu0)
    # ATT (doubly robust): E[A(Y - mu0) - (1-A) e/(1-e) (Y - mu0)] / P(A=1)
    att_num = A * (Y - mu0) - (1 - A) * e / (1 - e) * (Y - mu0)
    return phi1, phi0, att_num


def cluster_se(scores: np.ndarray, clusters: np.ndarray) -> float:
    """SE of the mean of influence-function scores, clustered by customer."""
    n = len(scores)
    centered = scores - scores.mean()
    sums = pd.Series(centered).groupby(clusters).sum().to_numpy()
    return float(np.sqrt(np.sum(sums ** 2)) / n)


def run(df: pd.DataFrame, numeric_cols: list, label: str, rng_seed: int = 42) -> dict:
    X = design_matrix(df, numeric_cols)
    A = df["A"].to_numpy(dtype=np.float64)
    Y = df["Y"].to_numpy(dtype=np.float64)
    cl = df["customer_id"].to_numpy()
    n, p_treat = len(A), A.mean()
    t, c = A == 1, A == 0
    rows = []

    def add(est, estimand, val, se=np.nan, n_used=n):
        rows.append({"covariates": label, "estimator": est, "estimand": estimand,
                     "n_used": n_used, "estimate": val, "se": se,
                     "ci95_low": val - 1.96 * se, "ci95_high": val + 1.96 * se})

    # unadjusted (= TV, the total observed variation)
    tv = Y[t].mean() - Y[c].mean()
    se_tv = np.sqrt(Y[t].var(ddof=1) / t.sum() + Y[c].var(ddof=1) / c.sum())
    add("Unadjusted difference (TV)", "raw", tv, se_tv)

    # in-sample nuisance fits (for regression / IPW / plain AIPW)
    e, mu1, mu0 = fit_nuisances(X, A, Y, X)

    add("Regression (G-comp)", "ATE", np.mean(mu1 - mu0))
    add("Regression (G-comp)", "ETT", np.mean(mu1[t] - mu0[t]))

    w1 = A / e
    w0 = (1 - A) / (1 - e)
    add("IPW (Hajek)", "ATE", np.sum(w1 * Y) / np.sum(w1) - np.sum(w0 * Y) / np.sum(w0))
    w0_att = (1 - A) * e / (1 - e)
    add("IPW (Hajek)", "ETT", Y[t].mean() - np.sum(w0_att * Y) / np.sum(w0_att))

    phi1, phi0, att_num = aipw_scores(A, Y, e, mu1, mu0)
    add("AIPW", "ATE", np.mean(phi1 - phi0), cluster_se(phi1 - phi0, cl))

    keep = (e >= TRIM[0]) & (e <= TRIM[1])
    add(f"AIPW trimmed {TRIM}", "ATE (overlap pop.)",
        np.mean((phi1 - phi0)[keep]), cluster_se((phi1 - phi0)[keep], cl[keep]), int(keep.sum()))

    # cross-fitted AIPW = DML (Lecture 4): nuisances fit on K-1 folds, scored on the held-out fold.
    # folds are split by customer so one customer's accounts never straddle train/test.
    rng = np.random.default_rng(rng_seed)
    uniq = np.unique(cl)
    fold_of_customer = pd.Series(rng.integers(0, N_FOLDS, size=len(uniq)), index=uniq)
    fold = fold_of_customer.loc[cl].to_numpy()
    e_cf, mu1_cf, mu0_cf = np.empty(n), np.empty(n), np.empty(n)
    for k in range(N_FOLDS):
        tr, te = fold != k, fold == k
        e_cf[te], mu1_cf[te], mu0_cf[te] = fit_nuisances(X[tr], A[tr], Y[tr], X[te])

    p1, p0, an = aipw_scores(A, Y, e_cf, mu1_cf, mu0_cf)
    ate_dml = np.mean(p1 - p0)
    add("DML (cross-fit AIPW)", "ATE", ate_dml, cluster_se(p1 - p0, cl))
    # ETT score: (an - A * ETT) / P(A=1)
    ett_dml = np.mean(an) / p_treat
    add("DML (cross-fit AIPW)", "ETT", ett_dml, cluster_se((an - A * ett_dml) / p_treat, cl))

    keep_cf = (e_cf >= TRIM[0]) & (e_cf <= TRIM[1])
    add(f"DML trimmed {TRIM}", "ATE (overlap pop.)",
        np.mean((p1 - p0)[keep_cf]), cluster_se((p1 - p0)[keep_cf], cl[keep_cf]), int(keep_cf.sum()))

    # Potential-outcome means (needed for risk ratios / E-values, Lecture 10)
    ey1, ey0 = np.mean(p1), np.mean(p0)
    ey1_t = Y[t].mean()
    ey0_t = ey1_t - ett_dml

    diag = {
        "covariates": label,
        "n": n,
        "n_treated": int(t.sum()),
        "n_columns_in_Z": X.shape[1] - 1,
        "ps_median_treated": np.median(e_cf[t]),
        "ps_median_control": np.median(e_cf[c]),
        "share_treated_ps_gt_0.99": np.mean(e_cf[t] > 0.99),
        "share_control_ps_lt_0.01": np.mean(e_cf[c] < 0.01),
        "max_ate_weight": float(np.max(np.where(A == 1, 1 / e_cf, 1 / (1 - e_cf)))),
        "E[Y(1)]_dml": ey1, "E[Y(0)]_dml": ey0, "RR_ate_dml": ey1 / ey0,
        "E[Y(1)|A=1]": ey1_t, "E[Y(0)|A=1]_dml": ey0_t, "RR_ett_dml": ey1_t / ey0_t,
        # Lecture 9: TV = ETT + spurious part (confounding), so spurious = TV - ETT
        "TV_raw_gap": tv, "ETT_dml": ett_dml, "spurious_TV_minus_ETT": tv - ett_dml,
        "share_of_TV_spurious": (tv - ett_dml) / tv if tv != 0 else np.nan,
    }
    return {"table": pd.DataFrame(rows), "diag": diag, "X": X, "A": A, "e": e_cf}


def balance_table(df: pd.DataFrame, A: np.ndarray, e: np.ndarray) -> pd.DataFrame:
    """SMDs before and after ETT weighting (controls weighted by e/(1-e))."""
    t, c = A == 1, A == 0
    w = e[c] / (1 - e[c])
    rows = []
    for col in FULL_NUMERIC:
        v = df[col].to_numpy(dtype=np.float64)
        pooled = np.sqrt(0.5 * (v[t].var(ddof=1) + v[c].var(ddof=1)))
        if pooled < 1e-12:
            continue
        smd_raw = (v[t].mean() - v[c].mean()) / pooled
        smd_w = (v[t].mean() - np.average(v[c], weights=w)) / pooled
        rows.append({"covariate": col, "SMD_unadjusted": smd_raw, "SMD_ETT_weighted": smd_w})
    return pd.DataFrame(rows).sort_values("SMD_unadjusted", key=abs, ascending=False)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_df(COHORT_PATH)
    print(f"Loaded {COHORT_PATH.name}: n = {len(df):,} | {round(time.perf_counter() - t0_start, 1)}s")

    results = []
    for numeric_cols, label in [(FULL_NUMERIC, "full"), (MINIMAL_NUMERIC, "minimal")]:
        res = run(df, numeric_cols, label)
        results.append(res)
        print(f"  done: {label} covariates | {round(time.perf_counter() - t0_start, 1)}s")

    table = pd.concat([r["table"] for r in results], ignore_index=True)
    diag = pd.DataFrame([r["diag"] for r in results])
    bal = balance_table(df, results[0]["A"], results[0]["e"])

    table.to_csv(OUT_DIR / f"estimates_landmark_{tag}.csv", index=False)
    diag.to_csv(OUT_DIR / f"diagnostics_landmark_{tag}.csv", index=False)
    bal.to_csv(OUT_DIR / f"balance_landmark_{tag}.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== ESTIMATES (Y = order within 30 days) ===")
    print(table.round(6).to_string(index=False))
    print("\n=== DIAGNOSTICS ===")
    print(diag.T.to_string(header=False, float_format=lambda x: f"{x:.6f}"))
    print("\n=== BALANCE: full covariates, before vs after ETT weighting ===")
    print(bal.round(4).to_string(index=False))
    print(f"\nSaved CSVs to: {OUT_DIR}")
    print(f"elapsed_sec: {round(time.perf_counter() - t0_start, 2)}")


if __name__ == "__main__":
    main()
