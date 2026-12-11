"""
Sensitivity checks for unobserved confounding on the 1-hour landmark cohort

What this runs:
  1. E-values for the full-covariate DML ETT (point estimate and lower 95% CI)
  2. Benchmarking observed binary covariates (RR_XU, RR_UY, and bias factor B)
     to see how strong a hidden confounder would need to be to explain the effect away
  3. Leave-one-group-out checks: drops each covariate block in turn and re-runs DML ETT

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
RESULTS = PROJECT_ROOT / "results"

N_FOLDS = 5
TRIM = (0.01, 0.99)

FULL_NUMERIC = [
    "log_base_events", "log_base_browse", "log_base_view_cart", "log_base_app_view",
    "log_base_history_hrs", "log_base_mins_to_L",
    "no_base_history",
    "any_app_submit", "any_app_declined", "any_promo", "any_campaign_click",
    "any_email_click", "any_catalog_mail", "any_affiliate", "any_activation", "any_prior_order",
]
CATEGORICAL = ["approval_ym", "approval_hour", "approval_dow"]

BINARY_BENCHMARKS = [
    "no_base_history", "any_campaign_click", "any_affiliate", "any_catalog_mail",
    "any_email_click", "any_promo", "any_app_submit", "any_app_declined",
    "any_activation", "any_prior_order",
]

GROUPS = {
    "Earlier browsing & timing": (
        ["log_base_events", "log_base_browse", "log_base_view_cart", "log_base_app_view",
         "log_base_history_hrs", "log_base_mins_to_L", "no_base_history"], []),
    "Marketing channel": (
        ["any_promo", "any_campaign_click", "any_email_click", "any_catalog_mail", "any_affiliate"], []),
    "Application & account history": (
        ["any_app_submit", "any_app_declined", "any_activation", "any_prior_order"], []),
    "Calendar (month, hour, weekday)": (
        [], ["approval_ym", "approval_hour", "approval_dow"]),
}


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


def design_matrix(df: pd.DataFrame, numeric_cols: list, cat_cols: list = None) -> np.ndarray:
    cat_cols = CATEGORICAL if cat_cols is None else cat_cols
    dummies = pd.get_dummies(df[cat_cols], drop_first=True, dtype=float)
    X_raw = pd.concat([df[numeric_cols], dummies], axis=1).to_numpy(dtype=np.float64)
    sd = X_raw.std(axis=0)
    keep = sd > 1e-12
    X_raw, sd = X_raw[:, keep], sd[keep]
    X = (X_raw - X_raw.mean(axis=0)) / sd
    return np.column_stack([np.ones(len(df)), X])


def fit_logit(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, max_iter: int = 30) -> np.ndarray:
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
    e = predict(X_pred, fit_logit(X_fit, A_fit, l2=1e-3))
    mu1 = predict(X_pred, fit_logit(X_fit[A_fit == 1], Y_fit[A_fit == 1]))
    mu0 = predict(X_pred, fit_logit(X_fit[A_fit == 0], Y_fit[A_fit == 0]))
    return e, mu1, mu0


def aipw_scores(A, Y, e, mu1, mu0):
    phi1 = mu1 + A / e * (Y - mu1)
    phi0 = mu0 + (1 - A) / (1 - e) * (Y - mu0)
    att_num = A * (Y - mu0) - (1 - A) * e / (1 - e) * (Y - mu0)
    return phi1, phi0, att_num


def cluster_se(scores: np.ndarray, clusters: np.ndarray) -> float:
    n = len(scores)
    centered = scores - scores.mean()
    sums = pd.Series(centered).groupby(clusters).sum().to_numpy()
    return float(np.sqrt(np.sum(sums ** 2)) / n)


def run_dml_ett(df: pd.DataFrame, numeric_cols: list, cat_cols: list, rng_seed: int = 42) -> dict:
    X = design_matrix(df, numeric_cols, cat_cols)
    A = df["A"].to_numpy(dtype=np.float64)
    Y = df["Y"].to_numpy(dtype=np.float64)
    cl = df["customer_id"].to_numpy()
    n, p_treat = len(A), A.mean()
    t = A == 1

    rng = np.random.default_rng(rng_seed)
    uniq = np.unique(cl)
    fold_of_customer = pd.Series(rng.integers(0, N_FOLDS, size=len(uniq)), index=uniq)
    fold = fold_of_customer.loc[cl].to_numpy()
    e_cf, mu1_cf, mu0_cf = np.empty(n), np.empty(n), np.empty(n)
    for k in range(N_FOLDS):
        tr, te = fold != k, fold == k
        e_cf[te], mu1_cf[te], mu0_cf[te] = fit_nuisances(X[tr], A[tr], Y[tr], X[te])

    _, _, an = aipw_scores(A, Y, e_cf, mu1_cf, mu0_cf)
    ett_dml = np.mean(an) / p_treat
    se_ett = cluster_se((an - A * ett_dml) / p_treat, cl)
    return {
        "estimate": ett_dml,
        "ci95_low": ett_dml - 1.96 * se_ett,
        "ci95_high": ett_dml + 1.96 * se_ett,
    }


def e_value(rr: float) -> float:
    """Lecture 10: r_min = RR + sqrt(RR (RR - 1)) for RR > 1 (use 1/RR if RR < 1)."""
    if rr < 1:
        rr = 1.0 / rr
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def bias_factor(rr_xu: float, rr_uy: float) -> float:
    return rr_xu * rr_uy / (rr_xu + rr_uy - 1.0)


def fixed_design(df: pd.DataFrame, numeric_cols: list):
    """Design matrix builder with scaling frozen on the observed data, so one column can be set to 0/1."""
    dummies = pd.get_dummies(df[CATEGORICAL], drop_first=True, dtype=float)
    base = pd.concat([df[numeric_cols], dummies], axis=1)
    raw = base.to_numpy(dtype=np.float64)
    mean, sd = raw.mean(axis=0), raw.std(axis=0)
    keep = sd > 1e-12
    cols = list(base.columns)

    def build(override: dict = None) -> np.ndarray:
        r = raw.copy()
        if override:
            for name, val in override.items():
                r[:, cols.index(name)] = val
        r = (r[:, keep] - mean[keep]) / sd[keep]
        return np.column_stack([np.ones(len(r)), r])

    return build


def main():
    # part 1: E-values from saved DML results
    diag = pd.read_csv(RESULTS / f"diagnostics_landmark_{tag}.csv").set_index("covariates")
    tab = pd.read_csv(RESULTS / f"estimates_landmark_{tag}.csv")
    row = tab[(tab.covariates == "full") & (tab.estimator == "DML (cross-fit AIPW)") & (tab.estimand == "ETT")].iloc[0]

    ey1_t = diag.loc["full", "E[Y(1)|A=1]"]
    rr_point = ey1_t / (ey1_t - row["estimate"])
    rr_low = ey1_t / (ey1_t - row["ci95_low"])
    ev = pd.DataFrame([
        {"quantity": "ETT point estimate", "ETT": row["estimate"], "RR": rr_point, "E_value": e_value(rr_point)},
        {"quantity": "ETT lower 95% CI", "ETT": row["ci95_low"], "RR": rr_low,
         "E_value": e_value(rr_low) if row["ci95_low"] > 0 else 1.0},
    ])

    # part 2: benchmark observed binary confounders
    df = load_df(COHORT_PATH)
    A = df["A"].to_numpy(dtype=np.float64)
    Y = df["Y"].to_numpy(dtype=np.float64)
    t, c = A == 1, A == 0
    build = fixed_design(df, FULL_NUMERIC)
    X = build()
    beta1 = fit_logit(X[t], Y[t])
    beta0 = fit_logit(X[c], Y[c])
    print(f"outcome models fit | {round(time.perf_counter() - t0_start, 1)}s")

    bench = []
    for g in BINARY_BENCHMARKS:
        v = df[g].to_numpy()
        p_t, p_c = v[t].mean(), v[c].mean()
        if min(p_t, p_c) <= 0 or max(p_t, p_c) >= 1:
            continue
        rr_xu = max(p_t / p_c, p_c / p_t, (1 - p_t) / (1 - p_c), (1 - p_c) / (1 - p_t))

        X1, X0 = build({g: 1.0}), build({g: 0.0})
        rr_uy = 1.0
        for beta, mask in [(beta1, t), (beta0, c)]:
            m1 = predict(X1[mask], beta).mean()
            m0 = predict(X0[mask], beta).mean()
            rr_uy = max(rr_uy, m1 / m0, m0 / m1)

        b = bias_factor(rr_xu, rr_uy)
        bench.append({
            "confounder": g,
            "share_treated": p_t, "share_control": p_c,
            "RR_XU": rr_xu, "RR_UY": rr_uy, "bias_factor": b,
            "explains_away_point": b >= rr_point,
            "explains_away_CI": b >= rr_low,
        })
    bench = pd.DataFrame(bench).sort_values("bias_factor", ascending=False)
    print(f"benchmarks done | {round(time.perf_counter() - t0_start, 1)}s")

    # part 3: leave one group out, re-estimate DML ETT
    leave = []
    for name, (drop_num, drop_cat) in GROUPS.items():
        cat_cols = [x for x in CATEGORICAL if x not in drop_cat]
        work_df = df
        if not cat_cols:
            work_df = df.assign(_const="0")
            cat_cols = ["_const"]
        cols = [x for x in FULL_NUMERIC if x not in drop_num]
        ett = run_dml_ett(work_df, cols, cat_cols)
        leave.append({
            "left_out": name,
            "ETT_without_group": ett["estimate"],
            "ci95_low": ett["ci95_low"], "ci95_high": ett["ci95_high"],
            "shift_vs_full": ett["estimate"] - row["estimate"],
        })
        print(f"  left out: {name} | {round(time.perf_counter() - t0_start, 1)}s")
    leave = pd.DataFrame(leave)

    # output
    ev.to_csv(RESULTS / f"evalues_landmark_{tag}.csv", index=False)
    bench.to_csv(RESULTS / f"benchmarks_landmark_{tag}.csv", index=False)
    leave.to_csv(RESULTS / f"leave_group_out_landmark_{tag}.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"\n=== E-VALUES (full-covariate DML ETT, landmark {LANDMARK_HOURS:g}h) ===")
    print(ev.round(4).to_string(index=False))
    print("\n=== BENCHMARKS: could a hidden U as strong as each observed confounder explain the effect away? ===")
    print(f"(explains away if bias_factor >= RR = {rr_point:.4f}; CI version uses RR = {rr_low:.4f})")
    print(bench.round(4).to_string(index=False))
    print(f"\n=== LEAVE ONE GROUP OUT (full DML ETT = {row['estimate']:.6f}) ===")
    print(leave.round(6).to_string(index=False))
    print(f"\nSaved CSVs to: {RESULTS}")
    print(f"elapsed_sec: {round(time.perf_counter() - t0_start, 2)}")


if __name__ == "__main__":
    main()