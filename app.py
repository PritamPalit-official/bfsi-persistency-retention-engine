"""Interactive Streamlit Command Center for BFSI Persistency & Retention ROI."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
SNAPSHOT = BASE_DIR / "assets" / "readout_snapshot.json"

st.set_page_config(
    page_title="BFSI Persistency & Retention ROI Command Center",
    page_icon="🏦",
    layout="wide",
)


@st.cache_data
def load_summary() -> dict:
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


summary = load_summary()

st.title("BFSI Policy Persistency, Survival Cohorts & Retention ROI")
st.caption(
    "DuckDB Star Schema cohorts (3m/6m/13m/25m) · Kaplan-Meier E-Mandate vs. Manual survival · "
    "Capacity-constrained agent callback prioritization."
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Policies Tracked", f"{summary['n_policies']:,}", f"{summary['n_billing_rows']:,} billing cycles")
k2.metric("Overall Lapse Rate", f"{summary['overall_lapse_rate_pct']:.2f}%")
k3.metric("Premium at Risk", f"INR {summary['lapsed_premium_mn_inr']:.2f}M", f"of {summary['total_premium_mn_inr']:.2f}M")
k4.metric("Lapse Model ROC-AUC", f"{summary['roc_auc']:.3f}", f"PR-AUC: {summary['pr_auc']:.3f}")

tab_cohort, tab_km, tab_roi, tab_queue = st.tabs(
    [
        "1. Channel Persistency & CLV at Risk",
        "2. Kaplan-Meier Survival Curves",
        "3. Retention Agent ROI Simulator",
        "4. Top Priority Callback Queue",
    ]
)

with tab_cohort:
    ch_df = pd.DataFrame(summary["channel_persistency"])
    clv_df = pd.DataFrame(summary["clv_at_risk"])
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("13th-Month Persistency by Channel & Payment Mode")
        piv_ch = ch_df.pivot(index="channel", columns="payment_mode", values="m13_persistency_pct")
        st.bar_chart(piv_ch)
    with c2:
        st.subheader("Lapsed Annual Premium by Region & Product (INR Mn)")
        piv_clv = clv_df.pivot(index="product", columns="region", values="lapsed_premium_mn_inr")
        st.dataframe(piv_clv.style.format("{:.2f}"), use_container_width=True)

with tab_km:
    st.subheader("Policy Survival Curves: E-Mandate vs. Manual Payment")
    km_frames = []
    for label, rows in summary["km_curves"].items():
        df_k = pd.DataFrame(rows)[["month", "survival_prob"]].rename(columns={"survival_prob": label}).set_index("month")
        km_frames.append(df_k)
    km_merged = pd.concat(km_frames, axis=1).ffill() * 100.0
    st.line_chart(km_merged)

with tab_roi:
    st.subheader("Capacity-Constrained Agent Outreach ROI")
    roi_df = pd.DataFrame(summary["roi_curve"]).set_index("capacity_pct")
    st.line_chart(roi_df[["roi_targeted_net_inr", "premium_only_net_inr", "random_outreach_net_inr"]])
    st.dataframe(roi_df, use_container_width=True)

with tab_queue:
    st.subheader("Highest Expected-ROI At-Risk Policies (Agent Action Queue)")
    q_df = pd.DataFrame(summary["top_priority_preview"])
    region_filter = st.multiselect("Filter Region", sorted(q_df["region"].unique()), default=sorted(q_df["region"].unique()))
    st.dataframe(q_df[q_df["region"].isin(region_filter)], use_container_width=True)
