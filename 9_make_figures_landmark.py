"""
Report figures for the landmark analysis. Reads the CSVs in results/ written by
the landmark estimation and sensitivity scripts (0.5h, 1h, 2h), and fits a
logistic propensity model directly on the 1h landmark cohort for the overlap plot.

"""
from pathlib import Path
import time
import duckdb
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

t0_start = time.perf_counter()

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent if HERE.name == "code" else HERE
DATA_DIR = PROJECT_ROOT / "data"
RESULTS = PROJECT_ROOT / "results"
OUT_DIR = PROJECT_ROOT / "figures"
MAIN_TAG = "1h"
TAGS = [("0p5h", "30 min"), ("1h", "1 hour"), ("2h", "2 hours")]

FULL_NUMERIC = [
    "log_base_events", "log_base_browse", "log_base_view_cart", "log_base_app_view",
    "log_base_history_hrs", "log_base_mins_to_L",
    "no_base_history",
    "any_app_submit", "any_app_declined", "any_promo", "any_campaign_click",
    "any_email_click", "any_catalog_mail", "any_affiliate", "any_activation", "any_prior_order",
]
CATEGORICAL = ["approval_ym", "approval_hour", "approval_dow"]

BLUE = "#257de0"      # categorical slot 1
ORANGE = "#f47230"    # categorical slot 2
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
LIGHT_BLUE = "#cce3fd"
LIGHT_ORANGE = "#fde0cf"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
})

LABELS = {
    "log_base_events": "Total events (log)", "log_base_browse": "Browse events (log)",
    "log_base_view_cart": "Cart views (log)", "log_base_app_view": "Application views (log)",
    "log_base_history_hrs": "History length (log hrs)", "log_base_mins_to_L": "Recency of last event (log)",
    "no_base_history": "No early history", "any_app_submit": "Any application submit",
    "any_app_declined": "Any application decline", "any_promo": "Any promotion",
    "any_campaign_click": "Any campaign click", "any_email_click": "Any email click",
    "any_catalog_mail": "Any catalog mail", "any_affiliate": "Any affiliate entry",
    "any_activation": "Prior account activation", "any_prior_order": "Any prior order",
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


def design_matrix(df: pd.DataFrame, numeric_cols: list) -> np.ndarray:
    """Standardized covariates + dummies for calendar variables + intercept."""
    dummies = pd.get_dummies(df[CATEGORICAL], drop_first=True, dtype=float)
    X_raw = pd.concat([df[numeric_cols], dummies], axis=1).to_numpy(dtype=np.float64)
    sd = X_raw.std(axis=0)
    keep = sd > 1e-12
    X_raw, sd = X_raw[:, keep], sd[keep]
    X = (X_raw - X_raw.mean(axis=0)) / sd
    return np.column_stack([np.ones(len(df)), X])


def fit_logit(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, max_iter: int = 30) -> np.ndarray:
    """L2-regularized logistic regression via IRLS."""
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


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, dpi=300)
    plt.close(fig)
    print(f"  saved {name}")


# ------------------------------------------------------------------ Figure 1
def fig1_design():
    """Timeline (when each variable is measured) + DAG."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5.6), gridspec_kw={"height_ratios": [1, 1.6]})

    # timeline
    ax1.set_xlim(0, 10); ax1.set_ylim(0, 2); ax1.axis("off")
    ax1.set_title("Study design: when each variable is measured", loc="left")
    spans = [(0.3, 4.8, LIGHT_BLUE, "Z: baseline covariates\n(all events before L)"),
             (4.8, 6.3, LIGHT_ORANGE, "X: cart / checkout\nin [L, t0)"),
             (6.3, 9.7, "#eeeeee", "Y: order within\n30 days after t0")]
    for x0, x1, fc, lab in spans:
        ax1.add_patch(patches.FancyBboxPatch((x0, 0.75), x1 - x0 - 0.06, 0.6,
                      boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec="none"))
        ax1.text((x0 + x1) / 2, 1.05, lab, ha="center", va="center", fontsize=8.2, color=INK)
    for x, lab in [(4.8, "L = t0 − 1 hr\n(landmark)"), (6.3, "t0\n(first web approval)")]:
        ax1.plot([x, x], [0.6, 1.5], color=INK, lw=1.2)
        ax1.text(x, 0.35, lab, ha="center", va="center", fontsize=7.8, color=INK2)

    # DAG
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 4.2); ax2.axis("off")
    ax2.set_title("Assumed causal diagram", loc="left")
    nodes = {
        "Z": (1.4, 3.1, "Z", "baseline behavior,\nchannel, calendar", BLUE, "-"),
        "U": (1.4, 0.8, "U", "unobserved intent,\ncredit readiness", INK2, "--"),
        "A": (4.6, 2.0, "X", "cart / checkout\nbefore approval", ORANGE, "-"),
        "M": (6.9, 3.3, "M", "application steps\nafter the cart", INK2, "-"),
        "Y": (8.6, 2.0, "Y", "30-day order", INK, "-"),
    }
    for k, (x, y, lab, sub, col, ls) in nodes.items():
        ax2.add_patch(patches.FancyBboxPatch((x - 0.85, y - 0.42), 1.7, 0.84,
                      boxstyle="round,pad=0.02,rounding_size=0.12", fc="white", ec=col, lw=1.6, ls=ls))
        ax2.text(x, y + 0.14, lab, ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK)
        ax2.text(x, y - 0.18, sub, ha="center", va="center", fontsize=6.8, color=INK2)

    def arrow(a, b, ls="-", col=INK2, rad=0.0):
        (x1, y1), (x2, y2) = nodes[a][:2], nodes[b][:2]
        ax2.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3, ls=ls, shrinkA=34, shrinkB=34,
                                     connectionstyle=f"arc3,rad={rad}", mutation_scale=11))
    arrow("Z", "A"); arrow("Z", "Y")
    arrow("U", "A", ls="--"); arrow("U", "Y", ls="--", rad=0.15)
    arrow("A", "Y", col=ORANGE); arrow("A", "M"); arrow("M", "Y")
    ax2.text(5.0, 0.15, "Adjust for Z only. M is a descendant of X (mediator), so it is excluded (back-door rule).\n"
             "Dashed: unobserved confounding, addressed by sensitivity analysis.",
             ha="center", va="center", fontsize=7.6, color=INK2)
    save(fig, "fig1_design_and_dag.png")


# ------------------------------------------------------------------ Old Figure 2 (GK and NR agreed to remove)
# def fig2_balance():
#     bal = pd.read_csv(RESULTS / f"balance_landmark_{MAIN_TAG}.csv")
#     bal = bal[bal.covariate != "any_prior_order"]
#     bal = bal.reindex(bal.SMD_unadjusted.abs().sort_values().index)
#     y = np.arange(len(bal))
#     fig, ax = plt.subplots(figsize=(7, 4.6))
#     ax.axvspan(-0.1, 0.1, color="#f3f3f3", zorder=0)
#     ax.axvline(0, color=INK2, lw=0.8)
#     for yi, a, b in zip(y, bal.SMD_unadjusted, bal.SMD_ETT_weighted):
#         ax.plot([a, b], [yi, yi], color=GRID, lw=1.5, zorder=1)
#     ax.scatter(bal.SMD_unadjusted, y, s=40, color=INK2, label="Before weighting", zorder=3,
#                edgecolor="white", linewidth=1.2)
#     ax.scatter(bal.SMD_ETT_weighted, y, s=40, color=BLUE, label="After weighting", zorder=3,
#                edgecolor="white", linewidth=1.2)
#     ax.set_yticks(y)
#     ax.set_yticklabels([LABELS.get(c, c) for c in bal.covariate], fontsize=8)
#     ax.set_xlabel("Standardized mean difference (treated − control); shaded band = |SMD| < 0.1")
#     ax.set_title("Covariate balance before and after weighting (1-hour cutoff)", loc="left")
#     ax.legend(frameon=False, loc="lower left", fontsize=8)
#     ax.grid(axis="x", color=GRID, lw=0.6)
#     save(fig, "fig2_balance.png")


# ------------------------------------------------------------------ Figure 2 (was Figure 3)
def fig2_overlap():
    df = load_df(DATA_DIR / f"cohort_landmark_{MAIN_TAG}.parquet")
    X = design_matrix(df, FULL_NUMERIC)
    A = df["A"].to_numpy(dtype=np.float64)
    e = predict(X, fit_logit(X, A, l2=1e-3))
    bins = np.logspace(-4, 0, 41)
    fig, ax = plt.subplots(figsize=(7, 3.9))
    ax.hist(np.clip(e[A == 0], 1e-4, 1), bins=bins, density=True, color=INK2, alpha=0.45,
            label=f"Control (X=0), n = {int((A == 0).sum()):,}")
    ax.hist(np.clip(e[A == 1], 1e-4, 1), bins=bins, density=True, color=ORANGE, alpha=0.55,
            label=f"Treated (X=1), n = {int((A == 1).sum()):,}")
    ax.set_xscale("log")
    ymax = ax.get_ylim()[1] * 1.12
    ax.set_ylim(0, ymax)
    for x in (0.01, 0.99):
        ax.axvline(x, color=INK, lw=0.9, ls=":")
    ax.annotate("trim at 0.01", xy=(0.01, ymax * 0.88), xytext=(6, 0),
                textcoords="offset points", ha="left", va="center",
                fontsize=7.5, color=INK2)
    ax.set_xlabel("Estimated propensity score P(X = 1 | Z) (log scale)")
    ax.set_ylabel("Density")
    ax.set_title("Propensity score overlap (1-hour cutoff)", loc="left", pad=22)
    ax.legend(frameon=False, fontsize=8, loc="lower left",
              bbox_to_anchor=(0.0, 1.01), ncol=2)
    save(fig, "fig2_overlap.png")


# ------------------------------------------------------------------ Figure 3 (was Figure 4)
def fig3_estimates():
    rows = []
    for tag, lab in TAGS:
        t = pd.read_csv(RESULTS / f"estimates_landmark_{tag}.csv")
        def get(cov, estim, estimand):
            r = t[(t.covariates == cov) & (t.estimator.str.startswith(estim)) & (t.estimand.str.startswith(estimand))].iloc[0]
            return r["estimate"], r["ci95_low"], r["ci95_high"]
        rows.append((lab, "Raw difference", *get("full", "Unadjusted", "raw")))
        rows.append((lab, "ETT, minimal Z", *get("minimal", "DML (cross", "ETT")))
        rows.append((lab, "ETT, full Z (main)", *get("full", "DML (cross", "ETT")))
        rows.append((lab, "ATE, overlap pop.", *get("full", "DML trimmed", "ATE")))
    d = pd.DataFrame(rows, columns=["cutoff", "quantity", "est", "lo", "hi"])
    qs = ["Raw difference", "ETT, minimal Z", "ETT, full Z (main)", "ATE, overlap pop."]
    colors = {"30 min": "#84b9f3", "1 hour": BLUE, "2 hours": "#0f4a96"}
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    for qi, q in enumerate(qs):
        for ci, (_, lab) in enumerate(TAGS):
            r = d[(d.quantity == q) & (d.cutoff == lab)].iloc[0]
            yy = len(qs) - 1 - qi + (1 - ci) * 0.22
            ax.plot([r.lo * 100, r.hi * 100], [yy, yy], color=colors[lab], lw=2, solid_capstyle="round")
            ax.scatter(r.est * 100, yy, color=colors[lab], s=36, zorder=3, edgecolor="white", linewidth=1,
                       label=f"Cutoff {lab}" if qi == 0 else None)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(qs)))
    ax.set_yticklabels(qs[::-1])
    ax.set_xlabel("Effect on 30-day order rate (percentage points), 95% CI")
    ax.set_title("Estimates across cutoffs and covariate sets (DML, 95% CI)", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "fig3_estimates.png")


# ------------------------------------------------------------------ Figure 4 (was Figure 5)
def fig4_decomposition():
    vals = []
    for tag, lab in TAGS:
        g = pd.read_csv(RESULTS / f"diagnostics_landmark_{tag}.csv").set_index("covariates").loc["full"]
        vals.append((lab, g["ETT_dml"] * 100, g["spurious_TV_minus_ETT"] * 100, g["TV_raw_gap"] * 100))
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for i, (lab, ett, sp, tv) in enumerate(vals[::-1]):
        ax.barh(i, ett, color=ORANGE, height=0.55, label="Causal (ETT)" if i == 0 else None)
        ax.barh(i, sp, left=ett + 0.03, color=INK2, alpha=0.55, height=0.55,
                label="Spurious (confounding)" if i == 0 else None)
        ax.text(ett / 2, i, f"{ett:.2f}", ha="center", va="center", fontsize=8, color="white")
        ax.text(ett + sp / 2, i, f"{sp:.2f}  ({sp / tv:.0%})", ha="center", va="center", fontsize=8, color=INK)
        ax.text(tv + 0.08, i, f"TV = {tv:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels([f"Cutoff {v[0]}" for v in vals[::-1]])
    ax.set_xlim(0, max(v[3] for v in vals) * 1.22)
    ax.set_xlabel("Percentage points")
    ax.set_title("Raw gap (TV) = causal effect on the treated + spurious part", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    save(fig, "fig4_decomposition.png")


# ------------------------------------------------------------------ Figure 5 (was Figure 6)
def fig5_sensitivity():
    ev = pd.read_csv(RESULTS / f"evalues_landmark_{MAIN_TAG}.csv")
    bench = pd.read_csv(RESULTS / f"benchmarks_landmark_{MAIN_TAG}.csv")
    bench = bench[bench.confounder != "any_prior_order"]
    rr_pt, rr_lo = ev.RR.iloc[0], ev.RR.iloc[1]
    e_pt = ev.E_value.iloc[0]

    lim = max(2.5, bench[["RR_XU", "RR_UY"]].to_numpy().max() * 1.3)
    xs = np.logspace(np.log10(1.001), np.log10(lim), 400)
    fig, ax = plt.subplots(figsize=(6.8, 5))
    for rr, ls, lab in [(rr_pt, "-", f"Explains away point estimate (RR = {rr_pt:.3f})"),
                        (rr_lo, "--", f"Explains away lower CI (RR = {rr_lo:.3f})")]:
        # bias factor B = x*y/(x+y-1) = rr  ->  y = rr*(x-1)/(x-rr), valid for x > rr
        x = xs[xs > rr * 1.0005]
        y = rr * (x - 1) / (x - rr)
        m = (y > 1) & (y <= lim)
        ax.plot(x[m], y[m], color=ORANGE, lw=2, ls=ls, label=lab)
    ax.scatter([e_pt], [e_pt], marker="D", s=40, color=ORANGE, zorder=4)
    ax.annotate(f"E-value = {e_pt:.2f}", (e_pt, e_pt), xytext=(14, 34), textcoords="offset points",
                fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.scatter(bench.RR_XU, bench.RR_UY, s=38, color=BLUE, zorder=3, edgecolor="white", linewidth=1.2,
               label="Observed confounders (benchmarks)")
    # label only confounders strong enough to explain the effect away (others stay unlabeled to avoid clutter)
    b = bench.RR_XU * bench.RR_UY / (bench.RR_XU + bench.RR_UY - 1)
    for (_, r), bf in zip(bench.iterrows(), b):
        if bf >= rr_lo:
            off = {"no_base_history": (12, -16), "any_email_click": (6, 8)}.get(r.confounder, (6, 6))
            ax.annotate(LABELS.get(r.confounder, r.confounder), (r.RR_XU, r.RR_UY), xytext=off,
                        textcoords="offset points", fontsize=7.4, color=INK,
                        ha="right" if off[0] < 0 else "left")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1, lim); ax.set_ylim(1, lim)
    ticks = [t for t in [1, 1.25, 1.5, 2, 3, 5, 10, 20] if t <= lim]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("RR_XU: confounder's association with carting (X)")
    ax.set_ylabel("RR_UY: confounder's association with ordering (Y)")
    ax.set_title("Sensitivity to an unobserved confounder U (Lecture 10)", loc="left")
    ax.text(1.02, lim / 1.15, "Unlabeled points fall below the curves.\nAbove/right of a curve: a U this strong\nwould explain the effect away",
            fontsize=7.6, color=INK2, va="top")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")
    save(fig, "fig5_sensitivity.png")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig1_design()
    fig3_estimates()
    fig4_decomposition()
    fig5_sensitivity()
    print("  fitting propensity model for overlap plot (a few minutes)...")
    fig2_overlap()
    print(f"Saved figures to: {OUT_DIR}")
    print(f"elapsed_sec: {round(time.perf_counter() - t0_start, 2)}")


if __name__ == "__main__":
    main()