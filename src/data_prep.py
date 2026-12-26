import pandas as pd
from src.config import RAW, CLEAN, TARGET

def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Value cleaning used for training. Safe to run on already-cleaned data."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map(lambda v: {0: "No", 1: "Yes"}.get(v, v))
    df = df.replace({"No internet service": "No", "No phone service": "No"})
    if TARGET in df.columns:
        df[TARGET] = df[TARGET].map(lambda v: {"No": 0, "Yes": 1}.get(v, v))
    return df

def load_and_clean() -> pd.DataFrame:
    return clean_frame(pd.read_csv(RAW).drop(columns="customerID"))

if __name__ == "__main__":
    d = load_and_clean()
    d.to_csv(CLEAN, index=False)
    print(d.shape, d[TARGET].mean())
