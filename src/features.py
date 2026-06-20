"""Feature engineering: turn cleaned authorizations into the utilization
features the GMM consumes.

Core idea: *capital utilization* = how much of an approved authorization has
actually been disbursed. Low utilization on a large, aging authorization is the
structural "approval-to-deployment gap" the analysis is built to surface.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def add_features(df: pd.DataFrame, current_fy: int | None = None) -> pd.DataFrame:
    """Append derived columns used downstream.

    Adds: utilization_ratio, undisbursed_amount, log_authorized,
    deal_age_years, and ensures term_years exists.
    """
    df = df.copy()

    # Utilization ratio, bounded to [0, 1] (disbursements can exceed the
    # original authorization after amendments; we cap for a clean rate).
    df["utilization_ratio"] = (df["disbursed"] / df["authorized"]).clip(0.0, 1.0)

    # Undisbursed capital. Prefer the reported column; otherwise derive it.
    if "undisbursed" in df.columns and df["undisbursed"].notna().any():
        derived = (df["authorized"] - df["disbursed"]).clip(lower=0.0)
        df["undisbursed_amount"] = df["undisbursed"].fillna(derived).clip(lower=0.0)
    else:
        df["undisbursed_amount"] = (df["authorized"] - df["disbursed"]).clip(lower=0.0)

    df["log_authorized"] = np.log1p(df["authorized"])

    # Deal age in years (older + undisbursed = higher structural risk).
    if "fiscal_year" in df.columns and df["fiscal_year"].notna().any():
        ref = current_fy or int(np.nanmax(df["fiscal_year"].to_numpy()))
        df["deal_age_years"] = (ref - df["fiscal_year"]).clip(lower=0.0)
    else:
        df["deal_age_years"] = 0.0

    # EXIM "Term" is categorical (Short/Medium/Long Term); encode ordinally.
    # Longer terms tend to disburse more slowly, so this is informative.
    if "term" in df.columns:
        df["term_ordinal"] = (
            df["term"].astype("string").str.strip().map(config.TERM_ORDINAL)
        )
    else:
        df["term_ordinal"] = pd.NA
    df["term_ordinal"] = pd.to_numeric(df["term_ordinal"], errors="coerce")
    if df["term_ordinal"].notna().any():
        df["term_ordinal"] = df["term_ordinal"].fillna(df["term_ordinal"].median())
    else:
        df["term_ordinal"] = 0.0

    return df


def feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return the modeling matrix (rows with complete features) and the
    feature list, dropping any rows with missing values in the GMM features."""
    features = [f for f in config.GMM_FEATURES if f in df.columns]
    complete = df.dropna(subset=features).reset_index(drop=True)
    return complete, features
