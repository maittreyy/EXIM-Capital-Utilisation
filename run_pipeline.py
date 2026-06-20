"""Local entry point for the EXIM capital-utilization analysis.

Runs the full flow with pandas + scikit-learn so it reproduces on a laptop. On
Databricks, use notebooks/01_exim_utilization_databricks.py to read at scale
with Spark; both paths share src/ and log to MLflow.

Usage:
    python run_pipeline.py
    python run_pipeline.py --csv data/sample_exim.csv
    python run_pipeline.py --no-mlflow --no-plots
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src import config, features, gmm_model, ingest, plots, tracking


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=config.DEFAULT_CSV)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args()

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = ingest.load_pandas(args.csv)
    df = features.add_features(df)
    matrix, feats = features.feature_matrix(df)

    total_auth = df["authorized"].sum()
    overall_util = df["disbursed"].sum() / total_auth
    print(
        f"Loaded {len(df):,} authorizations | "
        f"total authorized ${total_auth/1e9:,.1f}B | "
        f"overall utilization {overall_util:.1%}"
    )

    result = gmm_model.fit(matrix, feats)

    print("\n" + "=" * 70)
    print(f"GMM SELECTED: {result.n_components} components "
          f"(BIC {result.bic:,.0f}, silhouette {result.silhouette:.3f})")
    print("=" * 70)
    print(result.cluster_summary.to_string(index=False))
    print(f"\nLow-utilization / high-risk clusters: {result.low_util_clusters}")
    print(
        f"Flagged authorizations: {result.n_flagged:,}\n"
        f"Undisbursed capital in flagged segment: "
        f"${result.total_undisbursed_flagged/1e9:,.1f}B"
    )

    out_csv = config.OUTPUT_DIR / "scored_authorizations.csv"
    keep = [c for c in [
        "deal_id", "program", "fiscal_year", "authorized", "disbursed",
        "utilization_ratio", "undisbursed_amount", "deal_age_years",
        "cluster", "risk_score", "high_risk_flag",
    ] if c in result.scored.columns]
    result.scored[keep].to_csv(out_csv, index=False)
    result.cluster_summary.to_csv(config.OUTPUT_DIR / "cluster_summary.csv", index=False)
    print(f"\nSaved scored authorizations -> {out_csv}")

    if not args.no_plots:
        plots.utilization_by_cluster(result, config.OUTPUT_DIR / "utilization_by_cluster.png")
        plots.undisbursed_by_cluster(result, config.OUTPUT_DIR / "undisbursed_by_cluster.png")
        plots.risk_scatter(result, config.OUTPUT_DIR / "risk_scatter.png")
        print(f"Saved figures -> {config.OUTPUT_DIR}")

    if not args.no_mlflow:
        tracking.log_run(result, config.OUTPUT_DIR, register=not args.no_register)


if __name__ == "__main__":
    main()
