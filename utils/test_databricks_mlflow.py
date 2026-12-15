"""Check that MLflow can log to Databricks (remote tracking server).

    uv run python utils/test_databricks_mlflow.py
"""
import os
import sys
import time
from pathlib import Path

import mlflow
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

missing = [v for v in ("DATABRICKS_HOST", "DATABRICKS_TOKEN", "DATABRICKS_EMAIL") if not os.getenv(v)]
if missing:
    sys.exit(f"Missing in .env: {', '.join(missing)}")

host = os.environ["DATABRICKS_HOST"].rstrip("/")
email = os.environ["DATABRICKS_EMAIL"]
experiment_path = "/Shared/mlflow-connection-test"

print(f"Host       : {host}")
print(f"Experiment : {experiment_path}")

# "databricks" = use DATABRICKS_HOST + DATABRICKS_TOKEN from the environment
mlflow.set_tracking_uri("databricks")

try:
    experiment = mlflow.set_experiment(experiment_path)
except Exception as e:
    sys.exit(f"\nFAILED to open/create the experiment: {type(e).__name__}: {e}\n"
             f"Check the host URL, the token, and that the email matches your Databricks login.")

with mlflow.start_run(run_name=f"connection-test-{int(time.time())}") as run:
    mlflow.log_param("source", "local-pc")
    mlflow.log_metric("test_metric", 0.42)
    mlflow.set_tag("stage", "test")
    mlflow.log_text("hello from Advanced-RAG", artifact_file="test/hello.txt")

# read it back, to confirm the round trip
fetched = mlflow.get_run(run.info.run_id)
print("\nSUCCESS - logged and read back:")
print(f"  run id   : {run.info.run_id}")
print(f"  metric   : {fetched.data.metrics}")
print(f"  tags     : {{'stage': {fetched.data.tags.get('stage')!r}}}")
print(f"  artifacts: {[a.path for a in mlflow.MlflowClient().list_artifacts(run.info.run_id, 'test')]}")
print(f"\nOpen in browser: {host}/ml/experiments/{experiment.experiment_id}")