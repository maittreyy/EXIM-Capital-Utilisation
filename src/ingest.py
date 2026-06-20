"""Data ingestion for the EXIM authorizations file.

Two paths, same clean pandas output:

* ``load_spark`` — the Databricks path. Reads with Spark, parses currency
  strings, and returns a Spark DataFrame (call ``.toPandas()`` for modeling, or
  swap in Spark ML if you scale past memory). Used when running on a cluster.
* ``load_pandas`` — the local/CI path. Pure pandas, so the pipeline reproduces
  end-to-end on a laptop without a Spark runtime.

``clean_frame`` normalizes whichever source into the canonical schema the rest
of the project expects.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _resolve_columns(present: list[str]) -> dict[str, str]:
    """Map canonical names -> actual header, tolerant of case/spacing."""
    norm = {c.lower().strip(): c for c in present}
    resolved: dict[str, str] = {}
    for canonical, header in config.COLUMNS.items():
        key = header.lower().strip()
        if key in norm:
            resolved[canonical] = norm[key]
    return resolved


def _to_numeric(series: pd.Series) -> pd.Series:
    """Parse currency/number strings like '$1,234,567' into floats."""
    if series.dtype.kind in "if":
        return series.astype("float64")
    cleaned = (
        series.astype("string")
        .str.replace(r"[^0-9.\-]", "", regex=True)
        .replace("", pd.NA)
    )
    return pd.to_numeric(cleaned, errors="coerce")


# --------------------------------------------------------------------------- #
# Spark (Databricks) path
# --------------------------------------------------------------------------- #
def get_spark():
    """Return the active SparkSession (provided on Databricks) or build one."""
    from pyspark.sql import SparkSession

    return SparkSession.builder.appName("exim_capital_utilization").getOrCreate()


def load_spark(csv_path: str | Path):
    """Read the EXIM CSV with Spark and parse currency columns.

    Returns a Spark DataFrame. On Databricks you would typically point this at a
    Delta table or DBFS path instead of a local CSV.
    """
    from pyspark.sql import functions as F

    spark = get_spark()
    sdf = spark.read.csv(str(csv_path), header=True, inferSchema=False)

    resolved = _resolve_columns(sdf.columns)
    money_cols = ["authorized", "disbursed", "undisbursed", "outstanding"]
    select_exprs = []
    for canonical, header in resolved.items():
        col = F.col(f"`{header}`")
        if canonical in money_cols or canonical == "fiscal_year":
            col = F.regexp_replace(col, r"[^0-9.\-]", "").cast("double")
        select_exprs.append(col.alias(canonical))
    return sdf.select(*select_exprs)


# --------------------------------------------------------------------------- #
# Pandas path
# --------------------------------------------------------------------------- #
def load_pandas(csv_path: str | Path) -> pd.DataFrame:
    """Read the EXIM CSV with pandas into the canonical schema."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Download the EXIM authorizations "
            "export (see README), or run scripts/generate_sample_data.py."
        )
    raw = pd.read_csv(csv_path, dtype="string")
    resolved = _resolve_columns(list(raw.columns))
    if "authorized" not in resolved or "disbursed" not in resolved:
        raise ValueError(
            "Required columns (authorized/disbursed) not found. "
            f"Resolved: {resolved}. Edit config.COLUMNS to match your file."
        )
    out = pd.DataFrame({c: raw[h] for c, h in resolved.items()})
    return clean_frame(out)


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce types, keep only approved/active deals, and drop rows that cannot
    support a utilization analysis."""
    df = df.copy()
    for col in ("authorized", "disbursed", "undisbursed", "outstanding",
                "fiscal_year"):
        if col in df.columns:
            df[col] = _to_numeric(df[col])

    # Keep approved authorizations only (declined deals were never funded).
    if "decision" in df.columns:
        df = df[
            df["decision"].astype("string").str.strip().str.lower()
            == config.DECISION_COLUMN_APPROVED_VALUE.lower()
        ]
    # Drop deals cancelled after approval.
    if config.EXCLUDE_CANCELLED and "deal_cancelled" in df.columns:
        df = df[
            df["deal_cancelled"].astype("string").str.strip().str.lower() != "yes"
        ]

    df = df[df.get("authorized").notna() & (df["authorized"] > 0)]
    if "disbursed" in df.columns:
        df["disbursed"] = df["disbursed"].fillna(0.0).clip(lower=0.0)
    else:
        df["disbursed"] = 0.0
    return df.reset_index(drop=True)
