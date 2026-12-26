"""Score telecom customers with the saved churn model. No training happens here.

Usage:
    python main.py                          # the two bundled sample datasets
    python main.py file1.csv file2.csv      # your own CSV files
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

# src/ must be importable: the saved pipeline refers to src.features.add_features
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, TARGET  # noqa: E402
from src.data_prep import clean_frame  # noqa: E402

MODEL_PATH = MODELS_DIR / "best_pipeline.joblib"
OUTPUT_DIR = ROOT / "outputs"
SAMPLES = [ROOT / "data" / "sample_dataset_1.csv", ROOT / "data" / "sample_dataset_2.csv"]
ID_COL = "customerID"
# Columns created inside the pipeline by add_features, so inputs don't need them
ENGINEERED = {"tenure_group", "avg_charge", "num_services", "has_support", "is_autopay"}
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_model():
    """Return (pipeline, threshold, raw input columns) from the saved bundle."""
    bundle = joblib.load(MODEL_PATH)
    pipeline, threshold = bundle["pipeline"], float(bundle["threshold"])
    fitted_cols = pipeline.named_steps["prep"].feature_names_in_
    features = [c for c in fitted_cols if c not in ENGINEERED]
    return pipeline, threshold, features


def known_categories(pipeline) -> dict:
    """Category values the fitted encoder saw, per column."""
    prep = pipeline.named_steps["prep"]
    for name, encoder, cols in prep.transformers_:
        if name == "cat":
            return {c: set(v) for c, v in zip(cols, encoder.categories_) if c not in ENGINEERED}
    raise ValueError("Saved pipeline has no categorical encoder")


def prepare(df: pd.DataFrame, pipeline, features: list) -> pd.DataFrame:
    """Clean and validate a dataset. Bad values raise instead of being silently ignored."""
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"missing input columns: {missing}")
    if df.empty:
        raise ValueError("file has no rows")

    # A blank TotalCharges is normal only for brand-new customers (tenure 0)
    total_text = df["TotalCharges"].fillna("").astype(str).str.strip()
    total = pd.to_numeric(total_text, errors="coerce")
    bad = total.isna() & ~((total_text == "") & (pd.to_numeric(df["tenure"], errors="coerce") == 0))
    if bad.any():
        raise ValueError(f"TotalCharges is missing or not a number in {int(bad.sum())} row(s)")

    df = clean_frame(df)
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any() or (df[col] < 0).any():
            raise ValueError(f"column '{col}' has missing, non-numeric or negative values")
    if (df["tenure"] > 72).any():
        print("  WARNING: tenure above 72 months is outside the training range")

    for col, allowed in known_categories(pipeline).items():
        unknown = set(df[col].unique()) - allowed
        if unknown:
            raise ValueError(f"column '{col}' has unknown values: {sorted(map(str, unknown))}")

    if TARGET in df.columns:
        labelled = df[TARGET].dropna()
        if not labelled.isin([0, 1]).all():
            raise ValueError(f"'{TARGET}' must be Yes/No or 1/0")
    return df


def print_metrics(actual: pd.Series, predicted: pd.Series, proba: pd.Series) -> None:
    has_pos, has_neg = (actual == 1).any(), (actual == 0).any()
    print(f"  Metrics on {len(actual)} labelled rows:")
    print(f"    Accuracy : {accuracy_score(actual, predicted):.3f}")
    if has_pos:
        print(f"    Precision: {precision_score(actual, predicted, zero_division=0):.3f}")
        print(f"    Recall   : {recall_score(actual, predicted):.3f}")
        print(f"    F1-score : {f1_score(actual, predicted):.3f}")
    else:
        print("    Precision / Recall / F1: n/a (no actual churners)")
    if has_pos and has_neg:
        print(f"    ROC-AUC  : {roc_auc_score(actual, proba):.3f}")
        print(f"    PR-AUC   : {average_precision_score(actual, proba):.3f}")
    else:
        print("    ROC-AUC / PR-AUC: n/a (only one class present)")
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    print(f"    Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")


def run_dataset(path: Path, out_path: Path, pipeline, threshold: float, features: list) -> None:
    print(f"\nDataset: {path.name}")
    raw = pd.read_csv(path, dtype={ID_COL: str})
    df = prepare(raw, pipeline, features)

    X = df[features]  # only model inputs: no target, no customer ID
    proba = pipeline.predict_proba(X)[:, 1]
    predicted = (proba >= threshold).astype(int)  # saved threshold, never .predict()

    result = pd.DataFrame(index=df.index)
    if ID_COL in df.columns:
        result[ID_COL] = df[ID_COL]
    if TARGET in df.columns:
        result["actual_churn"] = df[TARGET].astype("Int64")
    result["churn_probability"] = proba
    result["predicted_churn"] = predicted
    result["threshold"] = threshold
    result.to_csv(out_path, index=False)

    n_churn = int(predicted.sum())
    print(f"  Customers processed     : {len(df)}")
    print(f"  Predicted to churn      : {n_churn}")
    print(f"  Predicted not to churn  : {len(df) - n_churn}")

    labelled = df[TARGET].notna() if TARGET in df.columns else None
    if labelled is not None and labelled.any():
        print_metrics(df.loc[labelled, TARGET].astype(int),
                      result.loc[labelled, "predicted_churn"],
                      result.loc[labelled, "churn_probability"])
    else:
        print("  Metrics skipped: no actual churn labels in this file")
    print(f"  Predictions saved to    : {out_path}")


def main(argv: list) -> int:
    paths = [Path(p) for p in argv] or SAMPLES
    try:
        pipeline, threshold, features = load_model()
    except Exception as e:
        print(f"ERROR: could not load the model from {MODEL_PATH}: {e}")
        return 1
    print(f"Model loaded: {MODEL_PATH.name}")
    print(f"Decision threshold (from saved model): {threshold}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    failures = 0
    for i, path in enumerate(paths, start=1):
        try:
            run_dataset(path, OUTPUT_DIR / f"predictions_dataset_{i}.csv",
                        pipeline, threshold, features)
        except (OSError, ValueError) as e:
            print(f"  ERROR: {e}")
            failures += 1

    print(f"\nDone: {len(paths) - failures} of {len(paths)} dataset(s) processed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
