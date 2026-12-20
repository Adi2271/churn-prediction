import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.preprocessing import FunctionTransformer
from src.config import NUM, BIN

SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tenure_group"] = pd.cut(df.tenure, [-1, 12, 24, 48, 72],
                                labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)
    df["avg_charge"] = df.TotalCharges / (df.tenure + 1)
    df["num_services"] = (df[SERVICES] == "Yes").sum(axis=1) + (df.InternetService != "No").astype(int)
    df["has_support"] = ((df.OnlineSecurity == "Yes") | (df.TechSupport == "Yes")).astype(int)
    df["is_autopay"] = df.PaymentMethod.str.contains("automatic").astype(int)
    return df

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat = [c for c in X.columns if c not in NUM + BIN]
    return ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("bin", "passthrough", BIN),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), cat),
    ])

def make_pipeline(clf, cat_cols, sampler=None):
    from imblearn.pipeline import Pipeline
    steps = [("fe", FunctionTransformer(add_features)),
             ("prep", build_preprocessor(cat_cols))]
    if sampler: steps.append(("smote", sampler))
    steps.append(("clf", clf))
    return Pipeline(steps)