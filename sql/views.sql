-- Analytical views for BFSI Policy Persistency, Early-Warning Signals, and CLV at Risk

CREATE OR REPLACE VIEW v_cohort_persistency AS
WITH policy_cohorts AS (
    SELECT
        issue_month,
        channel,
        autopay_enabled,
        COUNT(*) AS cohort_size,
        SUM(CASE WHEN observed_months >= 3  AND (lapsed_event = 0 OR observed_months > 3)  THEN 1 ELSE 0 END) AS active_m3,
        SUM(CASE WHEN observed_months >= 6  AND (lapsed_event = 0 OR observed_months > 6)  THEN 1 ELSE 0 END) AS active_m6,
        SUM(CASE WHEN observed_months >= 13 AND (lapsed_event = 0 OR observed_months > 13) THEN 1 ELSE 0 END) AS active_m13,
        SUM(CASE WHEN observed_months >= 25 AND (lapsed_event = 0 OR observed_months > 25) THEN 1 ELSE 0 END) AS active_m25
    FROM dim_policies
    GROUP BY issue_month, channel, autopay_enabled
)
SELECT
    issue_month,
    channel,
    autopay_enabled,
    cohort_size,
    ROUND(100.0 * active_m3 / cohort_size, 2) AS persistency_m3_pct,
    ROUND(100.0 * active_m6 / cohort_size, 2) AS persistency_m6_pct,
    ROUND(100.0 * active_m13 / cohort_size, 2) AS persistency_m13_pct,
    ROUND(100.0 * active_m25 / cohort_size, 2) AS persistency_m25_pct
FROM policy_cohorts
ORDER BY issue_month, channel, autopay_enabled;


CREATE OR REPLACE VIEW v_early_warning_signals AS
WITH pre_event_billing AS (
    SELECT
        b.policy_id,
        b.cycle_month,
        b.paid_status,
        b.grace_days,
        b.autopay_bounce,
        LAG(b.grace_days, 1, 0) OVER (PARTITION BY b.policy_id ORDER BY b.cycle_month) AS prev_grace_days,
        ROW_NUMBER() OVER (PARTITION BY b.policy_id ORDER BY b.cycle_month DESC) AS recency_rank
    FROM fact_billing_cycles b
    WHERE b.paid_status <> 'LAPSED'
),
policy_rollups AS (
    SELECT
        policy_id,
        COUNT(*) AS completed_cycles,
        SUM(autopay_bounce) AS total_bounces,
        SUM(CASE WHEN paid_status = 'GRACE_PAID' THEN 1 ELSE 0 END) AS grace_paid_cycles,
        ROUND(AVG(grace_days), 2) AS avg_grace_days,
        MAX(CASE WHEN recency_rank = 1 THEN grace_days ELSE 0 END) AS latest_grace_days,
        MAX(CASE WHEN recency_rank = 1 THEN prev_grace_days ELSE 0 END) AS prior_grace_days
    FROM pre_event_billing
    GROUP BY policy_id
)
SELECT
    p.policy_id,
    p.customer_id,
    p.channel,
    p.product,
    p.region,
    p.autopay_enabled,
    p.annual_premium,
    p.observed_months,
    p.lapsed_event,
    c.age,
    c.credit_score,
    c.income_band,
    COALESCE(r.completed_cycles, 0) AS completed_cycles,
    COALESCE(r.total_bounces, 0) AS total_bounces,
    COALESCE(r.grace_paid_cycles, 0) AS grace_paid_cycles,
    COALESCE(r.avg_grace_days, 0.0) AS avg_grace_days,
    COALESCE(r.latest_grace_days, 0) AS latest_grace_days,
    COALESCE(r.latest_grace_days - r.prior_grace_days, 0) AS grace_acceleration_days,
    i.days_since_agent_touch,
    i.support_tickets_6m,
    i.digital_app_logins_90d,
    CASE
        WHEN COALESCE(r.total_bounces, 0) >= 1
          OR COALESCE(r.latest_grace_days, 0) >= 10
          OR i.days_since_agent_touch >= 60 THEN 1
        ELSE 0
    END AS early_warning_flag
FROM dim_policies p
JOIN dim_customers c ON p.customer_id = c.customer_id
LEFT JOIN policy_rollups r ON p.policy_id = r.policy_id
LEFT JOIN fact_interactions i ON p.policy_id = i.policy_id;


CREATE OR REPLACE VIEW v_clv_at_risk AS
SELECT
    region,
    product,
    COUNT(*) AS total_policies,
    SUM(lapsed_event) AS lapsed_policies,
    ROUND(100.0 * SUM(lapsed_event) / COUNT(*), 2) AS lapse_rate_pct,
    ROUND(SUM(annual_premium) / 1e6, 3) AS total_premium_mn_inr,
    ROUND(SUM(CASE WHEN lapsed_event = 1 THEN annual_premium ELSE 0 END) / 1e6, 3) AS lapsed_premium_mn_inr
FROM dim_policies
GROUP BY region, product
ORDER BY lapsed_premium_mn_inr DESC;


CREATE OR REPLACE VIEW v_channel_persistency AS
SELECT
    channel,
    CASE WHEN autopay_enabled = 1 THEN 'Autopay (E-Mandate)' ELSE 'Manual Payment' END AS payment_mode,
    COUNT(*) AS policies,
    ROUND(AVG(annual_premium), 0) AS avg_annual_premium_inr,
    ROUND(100.0 * (1.0 - AVG(lapsed_event)), 2) AS overall_retention_pct,
    ROUND(100.0 * AVG(CASE WHEN observed_months >= 13 AND (lapsed_event = 0 OR observed_months > 13) THEN 1.0 ELSE 0.0 END), 2) AS m13_persistency_pct
FROM dim_policies
GROUP BY channel, autopay_enabled
ORDER BY m13_persistency_pct DESC;
