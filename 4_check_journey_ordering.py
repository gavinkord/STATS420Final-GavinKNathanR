#purpose: more high level checks
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = PROJECT_ROOT / "data" / "cleaned_events.parquet"

df = pd.read_parquet(PARQUET_PATH)

# check for placeholder IDs (0 or -1)
print("PLACEHOLDER ID CHECK")
for col in ["customer_id", "account_id"]:
    zero_cnt = (df[col] == 0).sum()
    neg1_cnt = (df[col] == -1).sum()
    print(f"{col}: == 0 -> {zero_cnt:,} rows | == -1 -> {neg1_cnt:,} rows")

# check correlation / direction between timestamp and journey_steps_until_end on a sample of 5,000 pairs
sample_pairs = (
    df[["customer_id", "account_id"]]
    .drop_duplicates()
    .sample(n=5000, random_state=42)
)
sub = df.merge(sample_pairs, on=["customer_id", "account_id"], how="inner")

# count how many times journey_steps_until_end == 1 occurs per pair in the sample
step1_per_pair = (
    sub[sub["journey_steps_until_end"] == 1]
    .groupby(["customer_id", "account_id"])
    .size()
)
print("\nSTEP == 1 FREQUENCY PER PAIR (5,000-PAIR SAMPLE)")
print(step1_per_pair.value_counts().head(10))

# check whether step == 1 sits at the MIN timestamp instead of MAX timestamp
min_ts = sub.groupby(["customer_id", "account_id"])["event_timestamp"].transform("min")
max_ts = sub.groupby(["customer_id", "account_id"])["event_timestamp"].transform("max")
s1 = sub[sub["journey_steps_until_end"] == 1]
print(f"Share of step==1 at pair's MIN timestamp: {(s1['event_timestamp'] == min_ts.loc[s1.index]).mean():.4f}")
print(f"Share of step==1 at pair's MAX timestamp: {(s1['event_timestamp'] == max_ts.loc[s1.index]).mean():.4f}")

# print 3 full timelines for pairs that include an order_shipped event
shipped_pairs = (
    df.loc[df["event_name"] == "order_shipped", ["customer_id", "account_id"]]
    .drop_duplicates()
    .head(3)
)
shipped_events = df.merge(shipped_pairs, on=["customer_id", "account_id"], how="inner")

print("\nSAMPLE FULL JOURNEYS WITH ORDER_SHIPPED")
for i, ((cid, aid), grp) in enumerate(shipped_events.groupby(["customer_id", "account_id"]), start=1):
    print(f"\n--- Pair {i}: customer_id={cid}, account_id={aid} (rows={len(grp)}) ---")
    grp_sorted = grp.sort_values(["event_timestamp", "journey_steps_until_end"])
    print(
        grp_sorted[["event_timestamp", "ed_id", "event_name", "stage", "journey_steps_until_end"]]
        .head(30)
        .to_string(index=False)
    )