#purpose: high level inspection of the cleaned_events.parquet file
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = PROJECT_ROOT / "data" / "cleaned_events.parquet"
DEFS_PATH = PROJECT_ROOT / "data" / "event-definitions.csv"

df = pd.read_parquet(PARQUET_PATH)
defs = pd.read_csv(DEFS_PATH)

#unique entities & journey/pair counts
n_customers = df["customer_id"].nunique()
n_accounts = df["account_id"].nunique()
n_pairs = df.groupby(["customer_id", "account_id"], observed=True).ngroups

pair_sizes = df.groupby(["customer_id", "account_id"], observed=True).size()

print("COUNTS")
print(f"Total rows:                  {len(df):,}")
print(f"Unique customer_id:          {n_customers:,}")
print(f"Unique account_id:           {n_accounts:,}")
print(f"Unique (customer, account):  {n_pairs:,}")
print(f"Events per (cust, acct) - median: {pair_sizes.median():.1f}, mean: {pair_sizes.mean():.1f}, max: {pair_sizes.max():,}")

# event counts, stage coverage, and definition alignment
print("\nEVENT & STAGE COUNTS")
event_counts = (
    df.groupby(["ed_id", "event_name", "stage"], observed=True, dropna=False)
    .size()
    .reset_index(name="row_count")
    .sort_values("row_count", ascending=False)
)
event_counts["pct"] = (event_counts["row_count"] / len(df) * 100).round(2)
print(event_counts.to_string(index=False))

print("\nSTAGE SUMMARY")
stage_counts = (
    df.groupby("stage", observed=True, dropna=False)
    .size()
    .reset_index(name="row_count")
    .sort_values("row_count", ascending=False)
)
stage_counts["pct"] = (stage_counts["row_count"] / len(df) * 100).round(2)
print(stage_counts.to_string(index=False))

# Check ed_ids in df vs event_definition_id in defs
df_ed_ids = set(df["ed_id"].unique())
def_ed_ids = set(defs["event_definition_id"].dropna().astype(int).unique())
print("\nDEFINITION ID ALIGNMENT")
print("In cleaned_events.parquet but NOT in event-definitions.csv:", sorted(df_ed_ids - def_ed_ids))
print("In event-definitions.csv but NOT in cleaned_events.parquet:", sorted(def_ed_ids - df_ed_ids))