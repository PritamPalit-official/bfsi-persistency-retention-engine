"""Kaplan-Meier survival curve estimation for insurance policy persistency cohorts."""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
import pandas as pd


def kaplan_meier_curve(durations: np.ndarray, events: np.ndarray) -> pd.DataFrame:
    """Compute exact product-limit Kaplan-Meier survival probabilities S(t)."""
    d = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    if len(d) == 0:
        raise ValueError("Input durations array cannot be empty.")

    order = np.argsort(d)
    d = d[order]
    e = e[order]

    unique_times = np.unique(d)
    survival = 1.0
    n_at_risk = len(d)
    rows = [{"month": 0.0, "at_risk": int(n_at_risk), "lapsed": 0, "survival_prob": 1.0}]

    for t in unique_times:
        mask_t = d == t
        events_t = int(e[mask_t].sum())
        total_t = int(mask_t.sum())
        if n_at_risk > 0 and events_t > 0:
            survival *= 1.0 - (events_t / n_at_risk)
        rows.append(
            {
                "month": float(t),
                "at_risk": int(n_at_risk),
                "lapsed": events_t,
                "survival_prob": float(survival),
            }
        )
        n_at_risk -= total_t

    return pd.DataFrame(rows)


def cohort_survival_by_group(
    policies_df: pd.DataFrame, group_col: str = "autopay_enabled"
) -> Dict[str, pd.DataFrame]:
    """Compute Kaplan-Meier survival curves stratified by a categorical/binary column."""
    curves: Dict[str, pd.DataFrame] = {}
    for val, sub in policies_df.groupby(group_col):
        label = (
            ("Autopay (E-Mandate)" if val == 1 else "Manual Payment")
            if group_col == "autopay_enabled"
            else str(val)
        )
        curves[label] = kaplan_meier_curve(
            sub["observed_months"].to_numpy(), sub["lapsed_event"].to_numpy()
        )
    return curves
