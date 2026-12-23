import sys
import json
from pathlib import Path

# Make `src` importable. The saved pipeline refers to src.features.add_features,
# and Streamlit only puts app/ on the path, not the project root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import streamlit as st

from src.config import MODELS_DIR, REPORTS_DIR, REFERENCE
from predict_tab import render_predict_tab
from results_tab import render_results_tab
from insights_tab import render_insights_tab
from monitoring_tab import render_monitoring_tab

MODEL_PATH = MODELS_DIR / "best_pipeline.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"

st.set_page_config(page_title="Telecom Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def load_bundle():
    bundle = joblib.load(MODEL_PATH)
    return bundle["pipeline"], bundle["threshold"]


@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text())


@st.cache_data
def load_reference():
    return pd.read_csv(REFERENCE)


pipe, threshold = load_bundle()
metrics = load_metrics()
reference = load_reference()

st.title("📉 Telecom Customer Churn Predictor")
st.caption(f"Model: {metrics['model']} · decision threshold: {threshold:.3f}")

tab_predict, tab_results, tab_insights, tab_monitor = st.tabs(
    ["Predict", "Model results", "Insights", "Monitoring"]
)

with tab_predict:
    render_predict_tab(pipe, threshold, reference)

with tab_results:
    render_results_tab(metrics, COMPARISON_PATH)

with tab_insights:
    render_insights_tab(REPORTS_DIR / "figures")

with tab_monitor:
    render_monitoring_tab()