# Databricks notebook source
# MAGIC %md
# MAGIC # Capital Utilization in Government-Backed Export Finance
# MAGIC
# MAGIC Databricks execution path for the EXIM authorizations analysis. Reads at
# MAGIC scale with Spark, fits a Gaussian Mixture Model to segment authorizations
# MAGIC by capital-utilization behavior, scores each deal with a probabilistic
# MAGIC risk score, and versions the model in **MLflow**.
# MAGIC
# MAGIC The reusable logic lives in `src/` so this notebook stays thin. Attach the
# MAGIC repo via Databricks Repos, or `%pip install` the package.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load with Spark
# MAGIC Point this at your Delta table / DBFS path. For local dev, a CSV works too.

# COMMAND ----------

from src import config, features, gmm_model, ingest, plots, tracking

SOURCE = "/dbfs/FileStore/exim/exim_authorizations.csv"  # <- adjust

sdf = ingest.load_spark(SOURCE)
print(f"Rows: {sdf.count():,}")
sdf.display() if hasattr(sdf, "display") else sdf.show(5)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Engineer utilization features
# MAGIC Spark handles the heavy read/parse; we move to pandas for scikit-learn
# MAGIC GMM (swap in `pyspark.ml.clustering.GaussianMixture` if you outgrow memory).

# COMMAND ----------

pdf = ingest.clean_frame(sdf.toPandas())
pdf = features.add_features(pdf)
matrix, feats = features.feature_matrix(pdf)

total_auth = pdf["authorized"].sum()
print(f"Total authorized: ${total_auth/1e9:,.1f}B")
print(f"Overall utilization: {pdf['disbursed'].sum()/total_auth:.1%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Fit GMM (BIC-selected) and score risk

# COMMAND ----------

result = gmm_model.fit(matrix, feats)
print(f"Components: {result.n_components} | silhouette {result.silhouette:.3f}")
print(f"Low-utilization clusters: {result.low_util_clusters}")
print(f"Undisbursed in flagged segment: ${result.total_undisbursed_flagged/1e9:,.1f}B")
display(result.cluster_summary) if "display" in dir() else print(result.cluster_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Version the model in MLflow

# COMMAND ----------

run_id = tracking.log_run(result, config.OUTPUT_DIR, register=True)
print(f"MLflow run: {run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Write scored authorizations back to a Delta table

# COMMAND ----------

spark_scored = ingest.get_spark().createDataFrame(result.scored)
(spark_scored.write.format("delta").mode("overwrite")
    .saveAsTable("exim.scored_authorizations"))
