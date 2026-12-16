<div align="center">

# BFSI Policy Persistency, Survival Cohorts & Retention ROI Engine

[![Python CI](https://github.com/PritamPalit-official/bfsi-persistency-retention-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/PritamPalit-official/bfsi-persistency-retention-engine/actions/workflows/ci.yml)
![DuckDB](https://img.shields.io/badge/SQL-DuckDB%20Star%20Schema-FFF000?logo=duckdb&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-4%20passed-brightgreen)

End-to-end Insurance / BFSI retention intelligence system tracking **12,000 policies across 227,663 billing cycles** using DuckDB cohort SQL views, Kaplan-Meier survival curves, leak-free lapse risk modeling, and capacity-constrained retention ROI optimization.


**Live Streamlit App:** [https://pritampalit-official-bfsi-persistency-retention-engi-app-4ys9hz.streamlit.app/](https://pritampalit-official-bfsi-persistency-retention-engi-app-4ys9hz.streamlit.app/)
</div>

---

## 1. Business Context & Problem Objective

In Indian life & health insurance, **13th-month persistency** drives long-term profitability far more than new customer acquisition. Rather than treating churn as a static accuracy score, this engine answers three executive decisions:
1. **Cohort & Payment-Mode Leakage:** Where does policy persistency break down across channels (`Agency`, `Bancassurance`, `Direct Digital`, `Corporate Broker`) and payment modes (`Autopay E-Mandate` vs. `Manual`)?
2. **Early-Warning Triggers:** Which non-leaking pre-lapse behavioral flags (`autopay_bounce`, `grace_acceleration_days`, `days_since_agent_touch`) warn operations early?
3. **Call-Center Allocation ROI:** Under fixed outreach capacity (e.g., `20%` of expiring policies at `INR 180/call`), which accounts maximize expected net INR retained?

---

## 2. Measured Results & Key Analytical Insights

- **Scale & Portfolio Health:** `12,000` policies (`227,663` billing cycles), `INR 478.32M` annualized premium (`INR 177.54M` cumulative lapse risk at `36.78%` overall lapse across observed cohorts).
- **E-Mandate Impact (Month-13 IRDAI Renewal Hurdle):**
  - `Corporate Broker (E-Mandate)`: **89.43%** 13m persistency vs. **75.82%** Manual.
  - `Agency (E-Mandate)`: **82.81%** 13m persistency vs. **58.82%** Manual (`+23.99 pp` retention advantage).
- **Leak-Free Behavioral Risk Model (`HistGradientBoostingClassifier`):** Achieved **`0.9033` ROC-AUC** and **`0.8596` PR-AUC** on stratified `75/25` holdout using strictly rate-normalized pre-lapse features (`bounce_rate`, `grace_paid_rate`, `grace_acceleration_days`, `days_since_agent_touch`).
- **Expected-Value Callback ROI (`20%` Capacity / 600 Calls):**
  - **ROI-Ranked Outreach:** **`INR 1,522,084`** expected net value preserved (**`3.18x`** higher than Random outreach at `INR 478,337`, and **`+44.8%`** above Naive Highest-Premium outreach at `INR 1,051,300`).
  - Optimal net portfolio value peaks at **`70%`** capacity (**`INR 2,254,506`**).

| Channel & Payment Mode Persistency | Kaplan-Meier Survival (E-Mandate vs. Manual) | Capacity-Constrained ROI Curve |
| :---: | :---: | :---: |
| ![Persistency and CLV Heatmap](images/cohort_persistency_heatmap.png) | ![Kaplan-Meier Survival](images/kaplan_meier_survival.png) | ![Retention ROI Curve](images/retention_roi_curve.png) |

---

## 3. Architecture & Deliverables

```text
bfsi-persistency-retention-engine/
├── sql/views.sql          # 4 DuckDB SQL views (v_cohort_persistency, v_early_warning_signals, v_clv_at_risk, v_channel_persistency)
├── retkit/
│   ├── config.py          # Business assumptions (INR 180 call cost, 22% NPV margin, 28% save lift)
│   ├── simulate.py        # Star Schema generator (dim_customers, dim_policies, fact_billing_cycles, fact_interactions)
│   ├── engine.py          # DuckDB warehouse builder & view query runner
│   ├── survival.py        # Pure NumPy/SciPy Kaplan-Meier product-limit survival estimator
│   ├── optimize.py        # Leak-free risk scorer & capacity ROI simulator
│   └── pipeline.py        # Generates charts, assets/readout_snapshot.json & Priority_Callback_Queue.xlsx
├── app.py                 # Interactive Streamlit Retention Command Center
├── tests/test_engine.py   # SQL-vs-Pandas parity, KM monotonicity, and ROI lift tests
└── docs/DECISIONS.md      # Leakage prevention & domain calibration notes
```

### Quickstart
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 1. Run unit & SQL-parity tests
python -m pytest -q

# 2. Generate Star Schema outputs, charts & Excel callback workbook
python -m retkit.pipeline

# 3. Launch interactive Streamlit Command Center
streamlit run app.py
```
