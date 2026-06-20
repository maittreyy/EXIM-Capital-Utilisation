"""Central configuration: paths, EXIM column mappings, and modeling defaults.

Column names below match the official EXIM "Data.gov Report" authorizations
file (dataset vbhv-d8am, "Authorizations From 10/01/2006 Thru ..."). See the
data dictionary:
https://img.exim.gov/s3fs-public/dataset/vbhv-d8am/EXIM_Data.gov_Report_Data_Dictionary.pdf

Adapting to a future export usually means editing only this module.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
DEFAULT_CSV = DATA_DIR / "exim_authorizations.csv"

# --------------------------------------------------------------------------- #
# Source column names (EXIM Data.gov Report schema).
# Matched case-insensitively in ingest.py; edit the right-hand strings if a
# future export renames headers.
# --------------------------------------------------------------------------- #
COLUMNS = {
    "deal_id": "Deal Number",
    "fiscal_year": "Fiscal Year",
    "decision": "Decision",
    "deal_cancelled": "Deal Cancelled",
    "program": "Program",
    "term": "Term",                                # categorical: Short/Medium/Long Term
    "authorized": "Approved/Declined Amount",
    "disbursed": "Disbursed/Shipped Amount",
    "undisbursed": "Undisbursed Exposure Amount",
    "outstanding": "Outstanding Exposure Amount",
    "country": "Country",
    "product": "Product Description",
}

# Only approved authorizations support a utilization analysis (declined deals
# were never funded). Cancelled-after-approval deals are excluded too.
DECISION_COLUMN_APPROVED_VALUE = "Approved"
EXCLUDE_CANCELLED = True

# EXIM "Term" is categorical; encode it ordinally for the model.
TERM_ORDINAL = {"Short Term": 1, "Medium Term": 2, "Long Term": 3}

# --------------------------------------------------------------------------- #
# Modeling
# --------------------------------------------------------------------------- #
GMM_FEATURES = [
    "utilization_ratio",
    "log_authorized",
    "deal_age_years",
    "term_ordinal",
]

GMM_N_COMPONENTS = list(range(2, 9))
GMM_COVARIANCE_TYPE = "full"
RANDOM_STATE = 42

LOW_UTILIZATION_THRESHOLD = 0.50
RISK_SCORE_FLAG_THRESHOLD = 0.50

MLFLOW_EXPERIMENT = "exim_capital_utilization"
MLFLOW_REGISTERED_MODEL = "exim_utilization_gmm"
