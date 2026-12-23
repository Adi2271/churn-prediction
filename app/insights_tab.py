from pathlib import Path
import streamlit as st


def render_insights_tab(fig_dir: Path):
    st.subheader("What drives churn?")

    # 1. Model-level view
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Feature importance (XGBoost)**")
        _show(fig_dir / "feature_importance.png")
    with col2:
        st.markdown("**SHAP summary**")
        _show(fig_dir / "shap_summary.png")

    # 2. Data-level view
    st.markdown("**Churn rate by category**")
    _show(fig_dir / "03_churn_by_cat.png")

    # 3. Takeaways
    st.markdown("### Key takeaways")
    st.markdown(
        "- Contract type and tenure matter most: month-to-month and new customers churn more.\n"
        "- Higher monthly charges push churn risk up.\n"
        "- Customers with tech support / security add-ons tend to stay.\n"
        "- Use these as hints for retention offers, not as proof of cause."
    )


def _show(path: Path):
    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.warning(f"Missing figure: {path.name}")