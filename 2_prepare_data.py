#NOTE - this file won't run anymore because we removed 'export.csv' (to save space)
# if you still want to run it, add 'export.csv' to 'data' folder

#purpose: clean data and compresss to .parquet
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "export.csv"
OUT_PATH = PROJECT_ROOT / "data" / "cleaned_events.parquet"

use_cols = [
    "customer_id",
    "account_id",
    "ed_id",
    "event_name",
    "event_timestamp",
    "journey_steps_until_end",
]

dtypes = {
    "customer_id": "int32",
    "account_id": "int32",
    "ed_id": "int16",
    "event_name": "string",
    "journey_steps_until_end": "int32",
}

df = pd.read_csv(RAW_PATH, usecols=use_cols, dtype=dtypes)
df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], format="ISO8601", utc=True)
df["event_name"] = df["event_name"].astype("category")

# layer in event definitions csv (so we're not jumping b/w two files)
defs = pd.read_csv(PROJECT_ROOT / "data" / "event-definitions.csv")
df = df.merge(
    defs[["event_definition_id", "stage", "milestone_number"]].drop_duplicates(),
    left_on="ed_id",
    right_on="event_definition_id",
    how="left",
)
df["stage"] = df["stage"].astype("category")

df.to_parquet(OUT_PATH, index=False)
print("Saved:", OUT_PATH, "Shape:", df.shape)