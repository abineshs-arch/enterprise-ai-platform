"""Module 3 - load support tickets and make a phrase-held-out split.

Each intent has 6 phrasings (phrase_id 0-5). We train on phrasings 0-3,
tune on 4 and test on 5, so the test set only has wordings the models
never saw. This is a fair test of real understanding, not memorising.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "support_tickets.json"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
CHARTS = REPORTS / "charts"

TASKS = ["category", "intent", "priority", "sentiment"]
TRAIN_PHRASES = [0, 1, 2, 3]
VAL_PHRASES = [4]
TEST_PHRASES = [5]
SEED = 42


def load_tickets():
    """Read the raw tickets, drop duplicate ticket_ids, tidy the text."""
    with open(RAW, encoding="utf-8") as f:
        rows = json.load(f)
    if isinstance(rows, dict):          # in case the list is wrapped in a key
        rows = next(iter(rows.values()))
    df = pd.DataFrame(rows)
    before = len(df)
    df = df.drop_duplicates(subset="ticket_id").reset_index(drop=True)
    df["text"] = df["text"].astype(str).str.strip()
    print(f"Loaded {before} tickets -> removed {before - len(df)} duplicates -> {len(df)}")
    return df


def split(df):
    """Phrase-held-out split: train / validation / test."""
    train = df[df["phrase_id"].isin(TRAIN_PHRASES)].reset_index(drop=True)
    val = df[df["phrase_id"].isin(VAL_PHRASES)].reset_index(drop=True)
    test = df[df["phrase_id"].isin(TEST_PHRASES)].reset_index(drop=True)
    return train, val, test


def task_data(df, task):
    """Rows that have a label for this task (priority has some missing)."""
    return df[df[task].notna()].reset_index(drop=True)


def label_list(train, task):
    """Sorted list of class names for a task (index = class id)."""
    return sorted(train[task].dropna().unique().tolist())


def load_splits():
    df = load_tickets()
    return split(df)


def main():
    MODELS.mkdir(exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)
    df = load_tickets()
    train, val, test = split(df)
    print(f"Train {len(train)} | Val {len(val)} | Test {len(test)}")

    # Leakage check: no exact same text in both train and test
    overlap = len(set(train["text"]) & set(test["text"]))
    print(f"Exact text overlap train/test: {overlap}")

    for task in TASKS:
        print(f"\n--- {task} ---")
        print("missing labels:", int(df[task].isna().sum()))
        print(pd.DataFrame({
            "train": train[task].value_counts(),
            "val": val[task].value_counts(),
            "test": test[task].value_counts(),
        }).fillna(0).astype(int))

    print("\nSample texts (intent = request_refund, one per phrasing):")
    sample = df[df["intent"] == "request_refund"].groupby("phrase_id").head(1)
    for _, r in sample.sort_values("phrase_id").iterrows():
        print(f"  [{r.phrase_id}] {r.text}")


if __name__ == "__main__":
    main()