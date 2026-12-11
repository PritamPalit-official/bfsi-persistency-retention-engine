"""Lapse risk scoring and capacity-constrained expected-value retention ROI optimizer."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from retkit.config import (
    AGENT_OUTREACH_COST_INR,
    COMMISSION_MARGIN_RATE,
    SAVE_RATE_LIFT,
    SEED,
)

# Strictly rate-normalized & non-censoring behavioral features (excludes raw completed_cycles to prevent temporal leakage)
FEATURE_COLS: List[str] = [
    "autopay_enabled",
    "annual_premium",
    "age",
    "credit_score",
    "bounce_rate",
    "grace_paid_rate",
    "avg_grace_days",
    "latest_grace_days",
    "grace_acceleration_days",
    "days_since_agent_touch",
    "support_tickets_6m",
    "digital_app_logins_90d",
    "channel_code",
    "product_code",
    "region_code",
]


def prepare_feature_frame(features_df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """Engineer leak-free behavioral rates and encode categorical columns."""
    df = features_df.copy()
    denom = df["completed_cycles"].clip(lower=1).astype(float)
    df["bounce_rate"] = df["total_bounces"].astype(float) / denom
    df["grace_paid_rate"] = df["grace_paid_cycles"].astype(float) / denom
    for col in ("channel", "product", "region"):
        df[f"{col}_code"] = df[col].astype("category").cat.codes
    return df, df["lapsed_event"].to_numpy(dtype=int)


def train_and_evaluate_risk_model(
    features_df: pd.DataFrame, seed: int = SEED
) -> Dict[str, object]:
    """Train HistGradientBoostingClassifier cleanly on stratified 75/25 split."""
    df, y = prepare_feature_frame(features_df)
    x = df[FEATURE_COLS]

    x_train, x_test, y_train, y_test, idx_tr, idx_te = train_test_split(
        x, y, df.index.to_numpy(), test_size=0.25, stratify=y, random_state=seed
    )

    clf = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.06,
        max_depth=5,
        random_state=seed,
    )
    clf.fit(x_train, y_train)
    probs = clf.predict_proba(x_test)[:, 1]

    roc = float(roc_auc_score(y_test, probs))
    pr_auc = float(average_precision_score(y_test, probs))

    scored_test = df.loc[idx_te].copy()
    scored_test["lapse_prob"] = probs
    scored_test["expected_gross_save_inr"] = (
        scored_test["lapse_prob"]
        * scored_test["annual_premium"]
        * COMMISSION_MARGIN_RATE
        * SAVE_RATE_LIFT
    )
    scored_test["expected_net_roi_inr"] = (
        scored_test["expected_gross_save_inr"] - AGENT_OUTREACH_COST_INR
    )

    return {
        "model": clf,
        "roc_auc": roc,
        "pr_auc": pr_auc,
        "scored_test": scored_test.sort_values("expected_net_roi_inr", ascending=False).reset_index(drop=True),
    }


def simulate_outreach_roi_curve(
    scored_test: pd.DataFrame,
    outreach_cost: float = AGENT_OUTREACH_COST_INR,
    save_lift: float = SAVE_RATE_LIFT,
    margin_rate: float = COMMISSION_MARGIN_RATE,
    fractions: Tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00),
) -> pd.DataFrame:
    """Compare Expected-Value ROI ranking against Naive Highest-Premium and Random outreach."""
    df = scored_test.copy()
    df["ev_save"] = df["lapse_prob"] * df["annual_premium"] * margin_rate * save_lift
    n = len(df)
    df_rand = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    df_ev = df.sort_values("ev_save", ascending=False).reset_index(drop=True)
    df_prem = df.sort_values("annual_premium", ascending=False).reset_index(drop=True)

    rows = []
    for frac in fractions:
        k = max(1, int(round(frac * n)))
        ev_net = float(df_ev.iloc[:k]["ev_save"].sum() - k * outreach_cost)
        prem_net = float(df_prem.iloc[:k]["ev_save"].sum() - k * outreach_cost)
        rand_net = float(df_rand.iloc[:k]["ev_save"].sum() - k * outreach_cost)
        rows.append(
            {
                "capacity_pct": round(frac * 100.0, 1),
                "calls_made": k,
                "roi_targeted_net_inr": round(ev_net, 2),
                "premium_only_net_inr": round(prem_net, 2),
                "random_outreach_net_inr": round(rand_net, 2),
            }
        )
    return pd.DataFrame(rows)
