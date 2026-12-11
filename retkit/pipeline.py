"""End-to-end runner generating charts, Excel agent queue, and JSON summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openpyxl
from openpyxl.styles import Font, PatternFill
import pandas as pd
import seaborn as sns

from retkit.config import (
    AGENT_OUTREACH_COST_INR,
    DEFAULT_CAPACITY_FRAC,
    N_POLICIES,
    SEED,
)
from retkit.engine import build_duckdb_warehouse, fetch_view
from retkit.optimize import simulate_outreach_roi_curve, train_and_evaluate_risk_model
from retkit.simulate import generate_bfsi_star_schema
from retkit.survival import cohort_survival_by_group

BASE_DIR = Path(__file__).resolve().parent.parent
IMG_DIR = BASE_DIR / "images"
ASSETS_DIR = BASE_DIR / "assets"
OUT_DIR = BASE_DIR / "outputs"


def export_priority_excel(scored_df: pd.DataFrame, out_path: Path, roi_df: pd.DataFrame) -> None:
    """Export formatted multi-sheet Excel Retention Queue for regional sales managers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    queue = scored_df[
        [
            "policy_id",
            "customer_id",
            "region",
            "channel",
            "product",
            "autopay_enabled",
            "annual_premium",
            "total_bounces",
            "latest_grace_days",
            "days_since_agent_touch",
            "lapse_prob",
            "expected_gross_save_inr",
            "expected_net_roi_inr",
        ]
    ].head(500).copy()

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        queue.to_excel(writer, sheet_name="Priority_Callback_Queue", index=False)
        roi_df.to_excel(writer, sheet_name="Capacity_ROI_Simulator", index=False)

    wb = openpyxl.load_workbook(out_path)
    header_fill = PatternFill("solid", fgColor="1E3A8A")
    header_font = Font(bold=True, color="FFFFFF")
    for sheet in wb.sheetnames:
        ws = wb[sheet]
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
        for col in ws.columns:
            max_len = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 28)
    wb.save(out_path)


def save_visuals(
    channel_df: pd.DataFrame,
    clv_df: pd.DataFrame,
    km_curves: Dict[str, pd.DataFrame],
    roi_df: pd.DataFrame,
) -> None:
    """Save 3 publication-grade visualizations to images/."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    # 1. Channel x Payment Mode Persistency & CLV at Risk
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    sns.barplot(data=channel_df, x="channel", y="m13_persistency_pct", hue="payment_mode", ax=axes[0])
    axes[0].set_title("13th-Month Policy Persistency by Channel & Payment Mode", fontweight="bold")
    axes[0].set_ylabel("13m Persistency (%)")
    axes[0].set_xlabel("Distribution Channel")
    axes[0].set_ylim(0, 105)
    axes[0].tick_params(axis="x", rotation=12)

    piv = clv_df.pivot(index="product", columns="region", values="lapsed_premium_mn_inr")
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[1])
    axes[1].set_title("Annual Lapsed Premium at Risk (INR Millions)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(IMG_DIR / "cohort_persistency_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Kaplan-Meier Survival Curves (Autopay vs Manual)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for label, curve in km_curves.items():
        ax.step(curve["month"], curve["survival_prob"] * 100.0, where="post", linewidth=2.4, label=label)
    ax.axvline(13, color="#dc2626", linestyle="--", linewidth=1.1, label="Month-13 Annual Renewal Hurdle")
    ax.set_title("Kaplan-Meier Policy Survival Curve: E-Mandate vs. Manual Payment", fontweight="bold")
    ax.set_xlabel("Policy Tenure (Months)")
    ax.set_ylabel("Active Policy Survival (%)")
    ax.set_ylim(25, 102)
    ax.legend()
    plt.tight_layout()
    fig.savefig(IMG_DIR / "kaplan_meier_survival.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Capacity-Constrained Retention ROI Curve
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(roi_df["capacity_pct"], roi_df["roi_targeted_net_inr"] / 1e5, marker="o", linewidth=2.5, color="#16a34a", label="Expected-Value ROI Queue")
    ax.plot(roi_df["capacity_pct"], roi_df["premium_only_net_inr"] / 1e5, marker="s", linewidth=2.0, color="#2563eb", label="Naive Highest-Premium Queue")
    ax.plot(roi_df["capacity_pct"], roi_df["random_outreach_net_inr"] / 1e5, marker="^", linewidth=1.8, linestyle="--", color="#64748b", label="Random Outreach")
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_title("Expected Net Retention Value vs. Call-Center Capacity (%)", fontweight="bold")
    ax.set_xlabel("% of Expiring Policies Contacted")
    ax.set_ylabel("Expected Net Value Preserved (INR Lakhs)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(IMG_DIR / "retention_roi_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(n_policies: int = N_POLICIES, seed: int = SEED) -> Dict[str, object]:
    """Execute end-to-end BFSI cohort SQL analytics, survival curves, risk scoring & Excel pack."""
    tables = generate_bfsi_star_schema(n_policies=n_policies, seed=seed)
    con = build_duckdb_warehouse(tables)

    cohort_df = fetch_view(con, "v_cohort_persistency")
    ew_df = fetch_view(con, "v_early_warning_signals")
    clv_df = fetch_view(con, "v_clv_at_risk")
    channel_df = fetch_view(con, "v_channel_persistency")

    km_curves = cohort_survival_by_group(tables["dim_policies"], group_col="autopay_enabled")
    risk_out = train_and_evaluate_risk_model(ew_df, seed=seed)
    roi_df = simulate_outreach_roi_curve(risk_out["scored_test"])

    save_visuals(channel_df, clv_df, km_curves, roi_df)
    export_priority_excel(
        risk_out["scored_test"],
        OUT_DIR / "Priority_Callback_Queue.xlsx",
        roi_df,
    )

    best_roi_row = roi_df.loc[roi_df["roi_targeted_net_inr"].idxmax()].to_dict()
    at_20 = roi_df[roi_df["capacity_pct"] == DEFAULT_CAPACITY_FRAC * 100.0].iloc[0].to_dict()
    policies_df = tables["dim_policies"]

    summary = {
        "n_policies": int(len(policies_df)),
        "n_billing_rows": int(len(tables["fact_billing_cycles"])),
        "overall_lapse_rate_pct": round(float(policies_df["lapsed_event"].mean() * 100.0), 2),
        "total_premium_mn_inr": round(float(policies_df["annual_premium"].sum() / 1e6), 2),
        "lapsed_premium_mn_inr": round(
            float(policies_df.loc[policies_df["lapsed_event"] == 1, "annual_premium"].sum() / 1e6), 2
        ),
        "roc_auc": round(risk_out["roc_auc"], 4),
        "pr_auc": round(risk_out["pr_auc"], 4),
        "best_roi_capacity": best_roi_row,
        "at_20pct_capacity": at_20,
        "channel_persistency": channel_df.to_dict(orient="records"),
        "clv_at_risk": clv_df.to_dict(orient="records"),
        "roi_curve": roi_df.to_dict(orient="records"),
        "km_curves": {k: v.to_dict(orient="records") for k, v in km_curves.items()},
        "top_priority_preview": risk_out["scored_test"].head(25).to_dict(orient="records"),
    }

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "readout_snapshot.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Policies: {summary['n_policies']:,} | Billing cycles: {summary['n_billing_rows']:,} | "
        f"ROC-AUC: {summary['roc_auc']} | PR-AUC: {summary['pr_auc']} | "
        f"Optimal Net Value @ {best_roi_row['capacity_pct']}%: INR {best_roi_row['roi_targeted_net_inr']:,.0f}"
    )
    return summary


if __name__ == "__main__":
    run_pipeline()
