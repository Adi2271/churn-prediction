from datetime import datetime

import pandas as pd
import streamlit as st

from src.config import ROOT

LOG_PATH = ROOT / "monitoring" / "predictions_log.csv"

CAT_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
RAW_COLS = [c for c in ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
            "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
            "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
            "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
            "MonthlyCharges", "TotalCharges"]]


def _log_prediction(row: dict, proba: float, label: str):
    entry = {**row, "proba": round(proba, 4), "label": label,
             "timestamp": datetime.now().isoformat(timespec="seconds")}
    LOG_PATH.parent.mkdir(exist_ok=True)
    pd.DataFrame([entry]).to_csv(
        LOG_PATH, mode="a", header=not LOG_PATH.exists(), index=False
    )


def render_predict_tab(pipeline, threshold, reference: pd.DataFrame):

    st.subheader("Predict churn for one customer")
    inputs = {}

    with st.form("predict_form"):
        cols = st.columns(3)
        # categorical dropdowns (options come from the training data)
        for i, c in enumerate(CAT_COLS):
            options = sorted(reference[c].dropna().unique().tolist())
            inputs[c] = cols[i % 3].selectbox(c, options)

        # numeric fields (limits come from the training data)
        n1, n2, n3 = st.columns(3)
        t = reference["tenure"]
        inputs["tenure"] = n1.number_input(
            "tenure (months)", min_value=int(t.min()), max_value=int(t.max()),
            value=int(t.median()), step=1)
        m = reference["MonthlyCharges"]
        inputs["MonthlyCharges"] = n2.number_input(
            "MonthlyCharges", min_value=float(m.min()), max_value=float(m.max()),
            value=float(m.median()))
        tc = reference["TotalCharges"]
        inputs["TotalCharges"] = n3.number_input(
            "TotalCharges", min_value=float(tc.min()), max_value=float(tc.max()),
            value=float(tc.median()))

        submitted = st.form_submit_button("Predict")

    if submitted:
        # 1-row DataFrame, same column order as training
        df = pd.DataFrame([inputs])[RAW_COLS]
        proba = float(pipeline.predict_proba(df)[0, 1])   # never .predict()
        churn = proba >= threshold
        label = "Likely to churn" if churn else "Likely to stay"

        st.metric("Churn probability", f"{proba:.1%}")
        (st.error if churn else st.success)(label)
        st.caption(f"Decision threshold: {threshold:.4f}")

        try:
            _log_prediction(inputs, proba, label)
        except OSError as e:
            st.warning(f"Couldn't write the log: {e}")