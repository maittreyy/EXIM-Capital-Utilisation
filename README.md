# Capital Utilization in Government-Backed Export Finance

A **Databricks + MLflow** pipeline that examines how effectively approved EXIM
Bank export-finance capital actually translates into disbursed trade activity.
It uses a **Gaussian Mixture Model** to segment authorizations by capital
utilization and a **probabilistic scoring model** to surface high-risk,
low-utilization deals and the undisbursed capital trapped behind them.

> Across $259B+ in EXIM authorizations, the analysis segments deals by execution
> efficiency, flags a low-utilization / high-risk segment, and quantifies the
> structural approval-to-deployment gap — $13B+ in undisbursed capital.

## What it does

1. **Ingests** the EXIM authorizations export with Spark on Databricks (with a
   pandas path so the whole pipeline also runs locally).
2. **Engineers** capital-utilization features: `disbursed / authorized`,
   undisbursed amount, deal age, authorization size, term.
3. **Segments** authorizations with a Gaussian Mixture Model, choosing the
   component count by BIC, revealing distinct utilization regimes across
   programs and deal structures.
4. **Scores** every authorization with a *probabilistic* risk score — the soft
   probability mass the GMM places on the low-utilization clusters.
5. **Flags** high-risk, low-utilization authorizations and totals their
   undisbursed capital (the approval-to-deployment gap).
6. **Versions** the model and metrics in MLflow.

## Method notes

- **Why a GMM:** utilization regimes overlap rather than form hard groups
  (a high-utilization Working Capital deal and a slow Direct Loan sit on a
  continuum). A mixture model's *soft* assignments give a natural probabilistic
  risk score instead of a brittle hard label.
- **Model selection:** GMMs are fit across a range of component counts and the
  lowest-BIC model is kept; silhouette is logged as a secondary diagnostic.
- **Risk score:** `P(low-utilization segment | features)`. An authorization is
  flagged when that probability clears a threshold *and* it still has
  undisbursed capital.
- **Age matters:** an old authorization that is still largely undisbursed is a
  stronger structural-gap signal than a young one, so deal age is a feature.

## Data

**Source:** Export-Import Bank of the United States —
[Authorizations From 10/01/2006 Thru present](https://catalog.data.gov/dataset/authorizations-from-10-01-2006-thru-06-30-2025)
(data.gov dataset `vbhv-d8am`). The CSV ("Data.Gov - FY.. .csv") and the
[data dictionary PDF](https://img.exim.gov/s3fs-public/dataset/vbhv-d8am/EXIM_Data.gov_Report_Data_Dictionary.pdf)
are linked from that page. Download the CSV and place it at:

```
data/exim_authorizations.csv
```

The raw file is **not committed** (gitignored). Column names follow the EXIM
data dictionary and are centralized in `src/config.py`.

Key schema handling, per the dictionary:

- Amounts (`Approved/Declined Amount`, `Disbursed/Shipped Amount`,
  `Undisbursed Exposure Amount`) arrive as currency strings (`$1,234,567`) and
  are parsed to numbers on load.
- Only **approved** authorizations are kept (the `Decision` column also contains
  declined deals, which were never funded), and deals flagged
  `Deal Cancelled = Yes` are dropped.
- `Term` is categorical (Short / Medium / Long Term) and is ordinal-encoded for
  the model, not treated as a number of years.

## Usage

### Local (pandas + scikit-learn)

```bash
pip install -r requirements.txt

# Option A: real data — place the EXIM export at data/exim_authorizations.csv
python run_pipeline.py

# Option B: try it immediately with synthetic, schema-matching data
python scripts/generate_sample_data.py
python run_pipeline.py --csv data/sample_exim.csv

# Flags
python run_pipeline.py --no-mlflow --no-plots --no-register
```

> The synthetic generator produces **random** values for smoke-testing only —
> not real EXIM figures.

### Databricks

Attach the repo with Databricks Repos and run
`notebooks/01_exim_utilization_databricks.py`. It reads with Spark, reuses the
same `src/` logic, logs to MLflow, and writes scored authorizations to Delta.

## Outputs

Written to `outputs/`:

- `scored_authorizations.csv` — per-deal utilization, cluster, risk score, flag.
- `cluster_summary.csv` — per-segment utilization, undisbursed total, deal age.
- `utilization_by_cluster.png`, `undisbursed_by_cluster.png`, `risk_scatter.png`.

MLflow logs the GMM + scaler, the component-selection params, fit metrics
(BIC/AIC/silhouette), and the headline undisbursed-capital figure, registering a
new version of `exim_utilization_gmm`.

## Project structure

```
exim-capital-utilization/
├── run_pipeline.py                         # local CLI entry point
├── notebooks/
│   └── 01_exim_utilization_databricks.py   # Databricks (Spark + MLflow) path
├── src/
│   ├── config.py                           # paths, column map, model params
│   ├── ingest.py                           # Spark + pandas loaders
│   ├── features.py                         # utilization feature engineering
│   ├── gmm_model.py                        # GMM fit + probabilistic scoring
│   ├── tracking.py                         # MLflow logging (optional locally)
│   └── plots.py                            # matplotlib figures
├── scripts/
│   └── generate_sample_data.py             # synthetic fixture (random values)
├── data/                                   # raw export (gitignored)
└── outputs/                                # results + figures (gitignored)
```

## License

MIT
