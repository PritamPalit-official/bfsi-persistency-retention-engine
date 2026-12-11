"""Unit and SQL-vs-Pandas parity tests for BFSI Persistency & Retention ROI Engine."""

from pathlib import Path
import numpy as np
import pandas as pd

from retkit.engine import build_duckdb_warehouse, fetch_view
from retkit.optimize import simulate_outreach_roi_curve, train_and_evaluate_risk_model
from retkit.simulate import generate_bfsi_star_schema
from retkit.survival import cohort_survival_by_group, kaplan_meier_curve


def test_star_schema_integrity_and_no_negative_premiums():
    tables = generate_bfsi_star_schema(n_policies=400, seed=42)
    assert set(tables.keys()) == {
        "dim_customers",
        "dim_policies",
        "fact_billing_cycles",
        "fact_interactions",
    }
    pol = tables["dim_policies"]
    assert len(pol) == 400
    assert (pol["annual_premium"] > 0).all()
    assert set(pol["lapsed_event"]).issubset({0, 1})


def test_sql_cohort_persistency_matches_pandas_exact():
    tables = generate_bfsi_star_schema(n_policies=500, seed=7)
    con = build_duckdb_warehouse(tables)
    sql_df = fetch_view(con, "v_channel_persistency").sort_values(["channel", "payment_mode"]).reset_index(drop=True)

    pol = tables["dim_policies"].copy()
    pol["payment_mode"] = np.where(pol["autopay_enabled"] == 1, "Autopay (E-Mandate)", "Manual Payment")
    pol["active_m13"] = ((pol["observed_months"] >= 13) & ((pol["lapsed_event"] == 0) | (pol["observed_months"] > 13))).astype(float)
    py_df = (
        pol.groupby(["channel", "payment_mode"], as_index=False)
        .agg(policies=("policy_id", "count"), m13_persistency_pct=("active_m13", lambda s: round(100.0 * s.mean(), 2)))
        .sort_values(["channel", "payment_mode"])
        .reset_index(drop=True)
    )

    assert sql_df["policies"].tolist() == py_df["policies"].tolist()
    assert np.allclose(sql_df["m13_persistency_pct"], py_df["m13_persistency_pct"], atol=0.02)


def test_kaplan_meier_monotonicity_and_bounds():
    durations = np.array([3, 6, 13, 13, 20, 25])
    events = np.array([1, 0, 1, 1, 0, 1])
    km = kaplan_meier_curve(durations, events)
    assert km["survival_prob"].iloc[0] == 1.0
    assert (km["survival_prob"].diff().dropna() <= 1e-12).all()
    assert (km["survival_prob"] >= 0.0).all()

    tables = generate_bfsi_star_schema(n_policies=600, seed=42)
    curves = cohort_survival_by_group(tables["dim_policies"], group_col="autopay_enabled")
    assert "Autopay (E-Mandate)" in curves and "Manual Payment" in curves


def test_risk_model_and_expected_value_roi_beats_random():
    tables = generate_bfsi_star_schema(n_policies=1200, seed=42)
    con = build_duckdb_warehouse(tables)
    ew = fetch_view(con, "v_early_warning_signals")
    out = train_and_evaluate_risk_model(ew, seed=42)

    assert 0.5 < out["roc_auc"] <= 1.0
    assert out["pr_auc"] > 0.1
    roi_df = simulate_outreach_roi_curve(out["scored_test"])
    at_20 = roi_df[roi_df["capacity_pct"] == 20.0].iloc[0]
    assert at_20["roi_targeted_net_inr"] > at_20["random_outreach_net_inr"]
