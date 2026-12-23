import streamlit as st
from monitoring.drift import compute_psi_table, MIN_ROWS

COLORS = {"OK": "#d4edda", "watch": "#fff3cd", "alert": "#f8d7da"}


def _color_flag(val):
    return f"background-color: {COLORS.get(val, '')}; color: black"


def render_monitoring_tab():
    st.subheader("Data drift (PSI)")
    st.caption(
        "Compares inputs people entered in the app against the training data. "
        "OK: PSI ≤ 0.1 | Watch: 0.1 to 0.25 | Alert: > 0.25"
    )

    table, n = compute_psi_table()

    if table is None:
        st.info(
            f"Not enough data yet: {n} prediction(s) logged, need at least {MIN_ROWS}. "
            "Make more predictions in the Predict tab."
        )
        return

    st.metric("Predictions logged", n)

    n_alert = int((table["flag"] == "alert").sum())
    n_watch = int((table["flag"] == "watch").sum())
    if n_alert:
        st.error(f"{n_alert} feature(s) in alert.")
    elif n_watch:
        st.warning(f"{n_watch} feature(s) on watch.")
    else:
        st.success("No drift detected.")

    st.dataframe(
        table.style.map(_color_flag, subset=["flag"]),
        use_container_width=True,
        hide_index=True,
    )