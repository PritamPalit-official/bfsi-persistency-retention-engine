"""Generate realistic Star Schema tables for BFSI policy persistency and billing analytics."""

from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd

from retkit.config import (
    CHANNELS,
    CHANNEL_PROBS,
    MAX_OBSERVED_MONTH,
    N_POLICIES,
    PRODUCTS,
    PRODUCT_PROBS,
    REGIONS,
    REGION_PROBS,
    SEED,
)


def generate_bfsi_star_schema(
    n_policies: int = N_POLICIES,
    seed: int = SEED,
) -> Dict[str, pd.DataFrame]:
    """Generate dim_customers, dim_policies, fact_billing_cycles, and fact_interactions."""
    rng = np.random.default_rng(seed)

    customer_ids = np.arange(100_001, 100_001 + n_policies)
    ages = np.clip(rng.normal(37, 9, n_policies).round().astype(int), 22, 65)
    income_band = rng.choice(["<5L", "5L-10L", "10L-20L", "20L+"], size=n_policies, p=[0.28, 0.36, 0.24, 0.12])
    regions = rng.choice(REGIONS, size=n_policies, p=REGION_PROBS)
    credit_score = np.clip(rng.normal(715, 65, n_policies).round().astype(int), 520, 880)

    dim_customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "age": ages,
            "income_band": income_band,
            "region": regions,
            "credit_score": credit_score,
        }
    )

    policy_ids = [f"POL-{200_001 + i}" for i in range(n_policies)]
    issue_months_offset = rng.integers(0, 24, size=n_policies)
    base_issue = pd.Timestamp("2023-01-01")
    issue_dates = pd.Series([base_issue + pd.DateOffset(months=int(m)) for m in issue_months_offset])

    channels = rng.choice(CHANNELS, size=n_policies, p=CHANNEL_PROBS)
    products = rng.choice(PRODUCTS, size=n_policies, p=PRODUCT_PROBS)
    autopay = rng.binomial(1, np.where(np.isin(channels, ["Direct Digital", "Corporate Broker"]), 0.72, 0.44))

    base_prem = np.select(
        [products == "Term Shield", products == "Health Plus", products == "Endowment Care", products == "ULIP Wealth"],
        [18_000, 24_000, 42_000, 68_000],
    )
    annual_premium = np.round(base_prem * rng.lognormal(0.0, 0.35, size=n_policies), -2).astype(float)
    annual_premium = np.clip(annual_premium, 8_000.0, 350_000.0)

    # Underlying hazard propensity per policy (monthly base + 13th-month renewal hurdle)
    risk_score = (
        -0.55 * autopay
        + 0.35 * (channels == "Agency").astype(float)
        - 0.25 * (channels == "Corporate Broker").astype(float)
        + 0.40 * (credit_score < 660).astype(float)
        + 0.20 * (income_band == "<5L").astype(float)
        + rng.normal(0.0, 0.35, size=n_policies)
    )
    base_monthly_lapse_prob = 1.0 / (1.0 + np.exp(-(-3.65 + risk_score)))

    # Simulate pre-renewal early-warning signals and billing history over MAX_OBSERVED_MONTH
    policy_records = []
    billing_rows = []
    interaction_rows = []

    for i in range(n_policies):
        max_obs = min(MAX_OBSERVED_MONTH, 30 - int(issue_months_offset[i]) + 6)
        max_obs = max(max_obs, 6)
        lapsed = 0
        duration = max_obs
        bounces = 0
        cum_grace = 0
        last_touch_days = int(rng.integers(15, 110))

        for m in range(1, max_obs + 1):
            # 13th-month and 25th-month annual renewal hurdles increase lapse pressure
            hurdle = 2.6 if m in (13, 25) else (1.5 if m % 6 == 0 else 1.0)
            p_m = min(0.65, float(base_monthly_lapse_prob[i]) * hurdle)
            missed_flag = int(rng.random() < p_m * (1.8 if autopay[i] == 0 else 1.0))
            grace_days = int(rng.integers(5, 29)) if missed_flag else int(rng.integers(0, 4))
            bounce = int(autopay[i] == 1 and missed_flag == 1)

            if missed_flag and rng.random() < (0.58 if m in (13, 25) else 0.42):
                lapsed = 1
                duration = m
                billing_rows.append(
                    {
                        "policy_id": policy_ids[i],
                        "cycle_month": m,
                        "due_date": (issue_dates.iloc[i] + pd.DateOffset(months=m)).strftime("%Y-%m-%d"),
                        "paid_status": "LAPSED",
                        "grace_days": grace_days,
                        "autopay_bounce": bounce,
                        "paid_amount": 0.0,
                    }
                )
                break

            bounces += bounce
            cum_grace += grace_days
            billing_rows.append(
                {
                    "policy_id": policy_ids[i],
                    "cycle_month": m,
                    "due_date": (issue_dates.iloc[i] + pd.DateOffset(months=m)).strftime("%Y-%m-%d"),
                    "paid_status": "GRACE_PAID" if missed_flag else "ON_TIME",
                    "grace_days": grace_days,
                    "autopay_bounce": bounce,
                    "paid_amount": round(annual_premium[i] / 12.0, 2),
                }
            )

        if rng.random() < 0.65:
            interaction_rows.append(
                {
                    "policy_id": policy_ids[i],
                    "customer_id": int(customer_ids[i]),
                    "days_since_agent_touch": last_touch_days,
                    "support_tickets_6m": int(rng.poisson(0.75 if lapsed else 0.25)),
                    "digital_app_logins_90d": int(rng.poisson(1.2 if lapsed else 4.2)),
                }
            )
        else:
            interaction_rows.append(
                {
                    "policy_id": policy_ids[i],
                    "customer_id": int(customer_ids[i]),
                    "days_since_agent_touch": last_touch_days + 20,
                    "support_tickets_6m": int(rng.poisson(0.5)),
                    "digital_app_logins_90d": int(rng.poisson(2.5)),
                }
            )

        policy_records.append(
            {
                "policy_id": policy_ids[i],
                "customer_id": int(customer_ids[i]),
                "issue_month": issue_dates.iloc[i].strftime("%Y-%m"),
                "channel": channels[i],
                "product": products[i],
                "region": regions[i],
                "autopay_enabled": int(autopay[i]),
                "annual_premium": float(annual_premium[i]),
                "observed_months": int(duration),
                "lapsed_event": int(lapsed),
                "status": "LAPSED" if lapsed else "ACTIVE",
            }
        )

    return {
        "dim_customers": dim_customers,
        "dim_policies": pd.DataFrame(policy_records),
        "fact_billing_cycles": pd.DataFrame(billing_rows),
        "fact_interactions": pd.DataFrame(interaction_rows),
    }
