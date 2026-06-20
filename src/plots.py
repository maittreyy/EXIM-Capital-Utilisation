"""Visualizations for the capital-utilization analysis (matplotlib only)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def utilization_by_cluster(result, out_path: str | Path) -> Path:
    """Box-style summary: utilization distribution per cluster."""
    scored, summary = result.scored, result.cluster_summary
    order = summary["cluster"].tolist()
    data = [scored.loc[scored["cluster"] == c, "utilization_ratio"] for c in order]

    fig, ax = plt.subplots(figsize=(9, 5))
    bp = ax.boxplot(data, vert=True, patch_artist=True, labels=[f"C{c}" for c in order])
    for i, patch in enumerate(bp["boxes"]):
        is_low = order[i] in result.low_util_clusters
        patch.set_facecolor("#c0392b" if is_low else "#2c7fb8")
        patch.set_alpha(0.7)
    ax.set_ylabel("Capital utilization ratio (disbursed / authorized)")
    ax.set_xlabel("GMM cluster (red = low-utilization / high-risk)")
    ax.set_title("Capital Utilization by GMM Segment")
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def undisbursed_by_cluster(result, out_path: str | Path) -> Path:
    """Total undisbursed capital per cluster, in $B."""
    s = result.cluster_summary.copy()
    s["undisbursed_b"] = s["total_undisbursed"] / 1e9
    colors = [
        "#c0392b" if c in result.low_util_clusters else "#2c7fb8"
        for c in s["cluster"]
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([f"C{c}" for c in s["cluster"]], s["undisbursed_b"], color=colors)
    ax.set_ylabel("Undisbursed capital ($B)")
    ax.set_xlabel("GMM cluster (red = low-utilization / high-risk)")
    ax.set_title("Undisbursed Capital by Segment")
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def risk_scatter(result, out_path: str | Path) -> Path:
    """Authorized amount vs utilization, colored by probabilistic risk score."""
    scored = result.scored
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(
        scored["authorized"] / 1e6,
        scored["utilization_ratio"],
        c=scored["risk_score"],
        cmap="RdYlBu_r",
        s=14,
        alpha=0.6,
        edgecolor="none",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Authorized amount ($M, log scale)")
    ax.set_ylabel("Capital utilization ratio")
    ax.set_title("Authorization Size vs Utilization (colored by risk score)")
    fig.colorbar(sc, label="Probabilistic risk score")
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
