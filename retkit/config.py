"""Central constants and business assumptions for BFSI Persistency & Retention ROI Engine."""

SEED: int = 42
N_POLICIES: int = 12_000
MAX_OBSERVED_MONTH: int = 30
COHORT_MILESTONES = (3, 6, 13, 25)

# Channel mix reflecting Indian life/health insurance distribution
CHANNELS = ("Agency", "Bancassurance", "Direct Digital", "Corporate Broker")
CHANNEL_PROBS = (0.38, 0.32, 0.20, 0.10)

REGIONS = ("West", "South", "North", "East")
REGION_PROBS = (0.34, 0.30, 0.24, 0.12)

PRODUCTS = ("Term Shield", "ULIP Wealth", "Endowment Care", "Health Plus")
PRODUCT_PROBS = (0.30, 0.25, 0.25, 0.20)

# Unit economics assumptions (INR) explicitly documented in DECISIONS.md
AGENT_OUTREACH_COST_INR: float = 180.0
SAVE_RATE_LIFT: float = 0.28          # Expected relative probability of saving an at-risk renewal via call + autopay link
COMMISSION_MARGIN_RATE: float = 0.22  # Net NPV margin share of annual premium preserved over 3-year horizon
DEFAULT_CAPACITY_FRAC: float = 0.20   # Top 20% queue capacity for retention call center
