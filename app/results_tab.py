import json
import pandas as pd
import streamlit as st


def render_results_tab(metrics, comparison_path):
    st.subheader("Final model: test set results")
    st.caption(f"Model: {metrics.get('model', 'XGBoost')} | threshold picked on validation, not test")

    # metric cards
    keys = [
        ("ROC-AUC", "roc_auc"),
        ("PR-AUC", "pr_auc"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1", "f1"),
    ]
    cols = st.columns(len(keys))
    for col, (label, key) in zip(cols, keys):
        val = metrics.get(key)
        col.metric(label, f"{val:.3f}" if isinstance(val, (int, float)) else "n/a")

    st.divider()
    st.subheader("Model comparison")
    if comparison_path.exists():
        df = pd.read_csv(comparison_path)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.warning("model_comparison.csv not found")

    with st.expander("Raw metrics.json"):
        st.json(metrics)