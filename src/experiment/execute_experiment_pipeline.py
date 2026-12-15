"""Run one experiment end to end and log it to local MLflow.


    uv run python src/experiment/execute_experiment_pipeline.py
    uv run python src/experiment/execute_experiment_pipeline.py --limit 3   # cheap trial on 3 goldens

Steps:
 1. VECTOR DB: build the collection for the current chunk_size / chunk_overlap /
    embedding model if it doesn't exist yet (reused if it does) - see
    app/vector_store.py:ensure_vector_store()
 2. set up local MLflow (mlflow.db + mlartifacts/), experiment "rag-app"
 3. clear stale `stage=challenger` tags
 4. log every params.yaml value + the Langfuse prompt name/label/version as params
 5. regenerate the evaluation dataset from scratch (RAG answers every golden)
 6. run all 7 metrics
 7. log mean score + pass rate per metric as MLflow metrics
 8. log artifacts: metrics summary, DeepEval results + report, system prompt,
    golden + evaluation datasets, params.yaml, code files
 9. tag the run stage=challenger, append it to historical_runs.json
10. tag phase: noise_threshold if the config is identical to the previous run's
    (same params.yaml after .env overrides, prompt version, goldens file, --limit),
    else historical_threshold. Std devs: uv run python utils/compute_thresholds.py

Goldens are NOT regenerated: every config is scored on the same fixed questions.

View runs:  local MLflow -> uv run mlflow ui --backend-store-uri sqlite:///mlflow.db  (http://127.0.0.1:5000)
            Databricks -> the experiment page in the workspace (MLFLOW_EXPERIMENT_NAME)
"""
import argparse
import logging
import re
import time
from pathlib import Path

import mlflow

from app.clients import app_params, params_config_evaluation as eval_params
from app.rag_workflow import get_system_prompt
from app.vector_store import ensure_vector_store
from config.parameter_config import golden_dataset_path, params_config
from evals.evaluate_rag_app import evaluate_app
from evals.generate_eval_dataset import generate_evaluation_dataset
from utils.mlflow_utils import (CHALLENGER, CONFIG_HASH_TAG, PHASE_TAG, STAGE_TAG, config_fingerprint,
                                decide_phase, demote_stale_challengers, experiment_name, log_run_info,
                                setup_mlflow, tracking_uri)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
REPORTS_DIR = ROOT_DIR / "reports"

logger = logging.getLogger(name="MLflow logger")
handler = logging.StreamHandler()
logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False
handler.setFormatter(logging.Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s"))

CODE_FILES = [
    "src/app/rag_workflow.py",
    "src/app/rag_workflow_with_guardrails.py",
    "src/app/guardrails.py",
    "src/app/clients.py",
    "src/app/vector_store.py",
    "src/app/vector_store_config.py",
    "src/evals/generate_eval_dataset.py",
    "src/evals/evaluate_rag_app.py",
    "src/evals/metrics.py",
    "src/evals/judge.py",
    "src/Golden/generate_goldens.py",
    "params.yaml",
]


def flatten_params(params_dict: dict) -> dict:
    flat = {}
    for key, value in params_dict.items():
        if isinstance(value, dict):
            for k, v in flatten_params(value).items():
                if k in flat:
                    raise ValueError(f"Duplicate key found: {k}")
                flat[k] = v
        else:
            if key in flat:
                raise ValueError(f"Duplicate key found: {key}")
            flat[key] = value
    return flat


def metric_key(name: str) -> str:
    # "answer correctness [GEval]" -> "answer correctness" (no stray trailing space)
    return re.sub(r"\s*\[GEval\]\s*$", "", name).strip()


def newest_file(directory: Path, pattern: str, since: float) -> Path | None:
    files = [f for f in directory.glob(pattern) if f.stat().st_mtime >= since]
    return max(files, key=lambda f: f.stat().st_mtime) if files else None


def run_experiment(limit: int | None = None) -> str:
    # STEP 1 - vector DB for the current params.yaml (built only if this chunk/embedding
    # config has no complete collection yet; otherwise reused at no cost)
    vs_stats = ensure_vector_store()
    logger.info(f"Vector store: {vs_stats['action']} {vs_stats['collection']} ({vs_stats['total_chunks']} chunks)")

    experiment_id = setup_mlflow()
    demoted = demote_stale_challengers(experiment_id)
    logger.info(f"Pre-flight: demoted {demoted} stale challenger run(s)")

    system_prompt = get_system_prompt()  # fail fast if the Langfuse prompt is missing
    started = time.time()

    # config fingerprint -> phase (same config as the previous run = noise run)
    params = flatten_params(params_config.model_dump())
    params.update({"prompt_version": system_prompt.version, "goldens_limit": limit or "all"})
    fingerprint = config_fingerprint(params, golden_dataset_path())
    phase, prev_run_id = decide_phase(experiment_id, params, fingerprint)
    logger.info(f"Config fingerprint {fingerprint} -> phase={phase} (previous run: {prev_run_id})")

    with mlflow.start_run() as run:
        # params: everything in params.yaml (after .env overrides) + prompt version
        mlflow.log_params(params)
        mlflow.set_tags({CONFIG_HASH_TAG: fingerprint, PHASE_TAG: phase})
        mlflow.set_tags({"vector_collection": vs_stats["collection"],
                         "vector_store_action": vs_stats["action"],
                         "prompt_name": app_params.prompt_name,
                         "prompt_label": app_params.prompt_label,
                         "prompt_version": str(system_prompt.version)})
        mlflow.log_metric("vector_store_chunks", vs_stats["total_chunks"])
        if vs_stats.get("embedding_tokens_est"):
            mlflow.log_metric("embedding_tokens_est", vs_stats["embedding_tokens_est"])
        logger.info("Parameters logged")

        # regenerate answers with the CURRENT params + prompt (never reuse old answers)
        eval_path = generate_evaluation_dataset(fresh=True, limit=limit)
        logger.info("Evaluation dataset created")

        summary = evaluate_app(limit=limit)
        logger.info("Evaluation complete")

        # metrics
        for name, s in summary.items():
            key = metric_key(name)
            mlflow.log_metric(key, s["mean_score"])
            mlflow.log_metric(f"{key} pass rate", s["pass_rate"])
        logger.info(f"Logged {len(summary)} metrics")

        # artifacts
        mlflow.log_artifact((REPORTS_DIR / "metrics_summary.json").as_posix(), "results")
        results_file = newest_file(REPORTS_DIR / eval_params.display_config.results_dir, "*.json", started)
        report_file = newest_file(REPORTS_DIR / eval_params.display_config.report_dir, "*.md", started)
        if results_file:
            mlflow.log_artifact(results_file.as_posix(), "results")
        if report_file:
            mlflow.log_artifact(report_file.as_posix(), "reports")

        mlflow.log_text(system_prompt.prompt, artifact_file="system_prompt.txt")
        mlflow.log_artifact(eval_path.as_posix(), "eval_dataset")
        mlflow.log_artifact(golden_dataset_path().as_posix(), "golden_dataset")
        for rel in CODE_FILES:
            path = ROOT_DIR / rel
            if path.exists():
                mlflow.log_artifact(path.as_posix(), "code")
        logger.info("Artifacts logged")

        mlflow.set_tag(STAGE_TAG, CHALLENGER)
        logger.info("Run tagged stage=challenger")

    log_run_info(run.info.run_id, run.info.run_name)
    logger.info(f"Run '{run.info.run_name}' ({run.info.run_id}) done. "
                f"Tracking: {tracking_uri()} | experiment: {experiment_name()}")
    return run.info.run_id


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N goldens (cheap trial)")
    run_experiment(ap.parse_args().limit)
