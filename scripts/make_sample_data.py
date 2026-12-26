"""Rebuild the two sample datasets from the existing TEST split (no training rows).

Run from the project root: python scripts/make_sample_data.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CLEAN, RAW, SEED, TARGET  # noqa: E402

SIZE = 200

_, X_test, _, y_test = joblib.load(ROOT / "data/processed/splits.joblib")
clean = pd.read_csv(CLEAN)
ids = pd.read_csv(RAW, usecols=["customerID"])  # same row order as clean.csv

rows = clean.loc[X_test.index]
rows.insert(0, "customerID", ids.loc[X_test.index, "customerID"])

# two disjoint samples, each keeping the test set's churn rate
first, rest = train_test_split(rows, train_size=SIZE, stratify=y_test, random_state=SEED)
second, _ = train_test_split(rest, train_size=SIZE, stratify=rest[TARGET], random_state=SEED)

for n, sample in enumerate([first, second], start=1):
    out = ROOT / "data" / f"sample_dataset_{n}.csv"
    sample.to_csv(out, index=False)
    print(out.name, sample.shape, f"churn rate {sample[TARGET].mean():.3f}")
