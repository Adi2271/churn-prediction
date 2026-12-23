from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "monitoring" / "predictions_log.csv"
REF_PATH = ROOT / "data" / "reference" / "train_reference.csv"

NOT_FEATURES = {"proba", "label", "timestamp", "Churn"}
EPS = 1e-4          # avoids log(0) when a bin is empty
MIN_ROWS = 30       # below this, PSI is too noisy to trust

def flag(psi: float) -> str:
    if psi > 0.25:
        return "alert"
    if psi > 0.1:
        return "watch"
    return "OK"


def _psi(ref_pct, cur_pct) -> float:
    ref_pct = np.clip(ref_pct, EPS, None)
    cur_pct = np.clip(cur_pct, EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    ref = pd.to_numeric(ref, errors="coerce").dropna()
    cur = pd.to_numeric(cur, errors="coerce").dropna()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(ref, edges)[0] / len(ref)
    cur_pct = np.histogram(cur, edges)[0] / len(cur)
    return _psi(ref_pct, cur_pct)


def _psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref.astype(str)) | set(cur.astype(str)))
    ref_pct = ref.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
    cur_pct = cur.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
    return _psi(ref_pct.values, cur_pct.values)


def compute_psi_table(log_path=LOG_PATH, ref_path=REF_PATH, min_rows=MIN_ROWS):
    """Returns (table, n_rows). table is None if there is not enough data."""
    if not Path(log_path).exists():
        return None, 0
    log = pd.read_csv(log_path)
    n = len(log)
    if n < min_rows:
        return None, n

    ref = pd.read_csv(ref_path)
    features = [c for c in ref.columns if c in log.columns and c not in NOT_FEATURES]

    rows = []
    for col in features:
        is_num = pd.api.types.is_numeric_dtype(ref[col]) and ref[col].nunique() > 10
        psi = _psi_numeric(ref[col], log[col]) if is_num else _psi_categorical(ref[col], log[col])
        rows.append({"feature": col, "type": "numeric" if is_num else "categorical",
                     "psi": round(psi, 4), "flag": flag(psi)})

    table = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    return table, n


if __name__ == "__main__":
    table, n = compute_psi_table()
    if table is None:
        print(f"Not enough data yet: {n} rows in log (need {MIN_ROWS}).")
    else:
        print(f"{n} rows in log")
        print(table.to_string(index=False))