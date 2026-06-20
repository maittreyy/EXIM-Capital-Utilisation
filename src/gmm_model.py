"""Gaussian Mixture Model segmentation + probabilistic risk scoring.

Pipeline:
1. Standardize the continuous features.
2. Fit GMMs across a range of component counts; select the best by BIC.
3. Characterize each cluster by its mean capital utilization.
4. Score every authorization with the model's *soft* probability of belonging
   to a low-utilization cluster — this is the probabilistic risk score.
5. Flag high-risk, low-utilization authorizations and total their undisbursed
   capital (the "approval-to-deployment gap").
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from . import config


@dataclass
class GMMResult:
    model: GaussianMixture
    scaler: StandardScaler
    features: list[str]
    n_components: int
    bic: float
    aic: float
    silhouette: float
    low_util_clusters: list[int]
    scored: pd.DataFrame
    cluster_summary: pd.DataFrame
    total_undisbursed_flagged: float
    n_flagged: int
    selection: pd.DataFrame = field(repr=False)


def _select_by_bic(X: np.ndarray) -> tuple[GaussianMixture, pd.DataFrame]:
    """Fit GMMs over the candidate component counts; pick the lowest BIC."""
    rows, best, best_bic = [], None, np.inf
    for k in config.GMM_N_COMPONENTS:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=config.GMM_COVARIANCE_TYPE,
            random_state=config.RANDOM_STATE,
            n_init=3,
            max_iter=300,
        ).fit(X)
        bic = gmm.bic(X)
        rows.append({"n_components": k, "bic": bic, "aic": gmm.aic(X)})
        if bic < best_bic:
            best, best_bic = gmm, bic
    return best, pd.DataFrame(rows)


def fit(df: pd.DataFrame, features: list[str]) -> GMMResult:
    """Fit the GMM, score authorizations, and summarize segments."""
    X_raw = df[features].to_numpy(dtype="float64")
    scaler = StandardScaler().fit(X_raw)
    X = scaler.transform(X_raw)

    model, selection = _select_by_bic(X)
    labels = model.predict(X)
    proba = model.predict_proba(X)  # soft assignment per cluster

    scored = df.copy()
    scored["cluster"] = labels
    sil = (
        float(silhouette_score(X, labels))
        if len(np.unique(labels)) > 1
        else float("nan")
    )

    # Characterize clusters by mean utilization; low-util clusters are the
    # "high-risk" segments.
    summary = (
        scored.groupby("cluster")
        .agg(
            n=("utilization_ratio", "size"),
            mean_utilization=("utilization_ratio", "mean"),
            median_utilization=("utilization_ratio", "median"),
            total_authorized=("authorized", "sum"),
            total_undisbursed=("undisbursed_amount", "sum"),
            mean_age_years=("deal_age_years", "mean"),
        )
        .reset_index()
        .sort_values("mean_utilization")
        .reset_index(drop=True)
    )

    low_util_clusters = summary.loc[
        summary["mean_utilization"] <= config.LOW_UTILIZATION_THRESHOLD, "cluster"
    ].tolist()

    # Probabilistic risk score = total soft probability mass on low-util
    # clusters. High score => the model thinks this deal looks like the
    # low-utilization segment.
    if low_util_clusters:
        risk_score = proba[:, low_util_clusters].sum(axis=1)
    else:  # fall back to the single lowest-utilization cluster
        fallback = int(summary.loc[0, "cluster"])
        low_util_clusters = [fallback]
        risk_score = proba[:, fallback]

    scored["risk_score"] = risk_score
    scored["high_risk_flag"] = (
        (scored["risk_score"] >= config.RISK_SCORE_FLAG_THRESHOLD)
        & (scored["undisbursed_amount"] > 0)
    )

    flagged = scored[scored["high_risk_flag"]]
    total_flagged = float(flagged["undisbursed_amount"].sum())

    return GMMResult(
        model=model,
        scaler=scaler,
        features=features,
        n_components=model.n_components,
        bic=float(model.bic(X)),
        aic=float(model.aic(X)),
        silhouette=sil,
        low_util_clusters=low_util_clusters,
        scored=scored,
        cluster_summary=summary,
        total_undisbursed_flagged=total_flagged,
        n_flagged=int(len(flagged)),
        selection=selection,
    )
