from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEAN = ROOT / "data/processed/clean.csv"
REFERENCE = ROOT / "data/reference/train_reference.csv"
FIG = ROOT / "reports/figures"

SEED = 42
TARGET = "Churn"
NUM = ["tenure", "MonthlyCharges", "TotalCharges", "avg_charge", "num_services"]
BIN = ["has_support", "is_autopay"]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"