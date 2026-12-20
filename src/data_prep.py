import pandas as pd
from src.config import RAW, CLEAN, TARGET

def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(RAW)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df = df.drop(columns="customerID")
    df = df.replace({"No internet service": "No", "No phone service": "No"})
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})
    return df

if __name__ == "__main__":
    d = load_and_clean()
    d.to_csv(CLEAN, index=False)
    print(d.shape, d[TARGET].mean())