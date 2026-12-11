#NOTE - this file runs on the ORIGINAL data ('export.csv')
# that file made collaborating difficult (due to its size), so we converted it to .parquet
# and deleted the original .csv file to save space. Thus, this file no longer runs

#purpose: perform initial review of the data to see what we're working with
from pathlib import Path
import pandas as pd

script_dir = Path(__file__).resolve().parent
project_dir = script_dir.parent
df = pd.read_csv(project_dir / "data" / "export.csv")

print("Shape (rows, columns):", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())

print("\nInfo & missing values:")
print(df.info())
print("\nMissing values per column:")
print(df.isna().sum())

print("\nSummary stats:")
print(df.describe())
