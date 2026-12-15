"""Copy the local MLflow history (mlflow.db + mlartifacts/) to Databricks MLflow.

Every run is recreated in the target experiment with the same name, start/end time,
status, params, full metric history, tags (stage / phase / config_hash ...) and artifacts.
Safe to re-run: runs already copied (tag migrated_from_run_id) are skipped.

    uv run python utils/migrate_mlflow_to_databricks.py --dry-run     # show what would be copied
    uv run python utils/migrate_mlflow_to_databricks.py               # copy
    uv run python utils/migrate_mlflow_to_databricks.py --target /Shared/rag-app --source rag-app

Needs DATABRICKS_HOST + DATABRICKS_TOKEN in .env. The local store is only read, never changed.
"""
import argparse
import json
import os
import tempfile
from pathlib import Path

import mlflow
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

LOCAL_URI = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"
TARGET_URI = "databricks"
MIGRATED_TAG = "migrated_from_run_id"
HISTORY_PATH = ROOT_DIR / "historical_runs.json"
MAP_PATH = ROOT_DIR / "mlflow_migration_map.json"


def chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def get_or_create_experiment(client: MlflowClient, name: str) -> str:
    exp = client.get_experiment_by_name(name)
    return exp.experiment_id if exp else client.create_experiment(name)


def already_migrated(client: MlflowClient, exp_id: str) -> dict[str, str]:
    """old run id -> new run id, for runs copied by an earlier migration."""
    runs = client.search_runs([exp_id], filter_string=f"tags.{MIGRATED_TAG} != ''", max_results=5000)
    return {r.data.tags[MIGRATED_TAG]: r.info.run_id for r in runs}


def copy_run(src: MlflowClient, dst: MlflowClient, run, dst_exp_id: str) -> str:
    # tags: our own tags (stage, phase, config_hash, prompt_* ...) + a few useful system ones
    keep_system = {"mlflow.note.content"}
    tags = {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.") or k in keep_system}
    tags[MIGRATED_TAG] = run.info.run_id

    new = dst.create_run(dst_exp_id, start_time=run.info.start_time,
                         run_name=run.info.run_name, tags=tags)
    new_id = new.info.run_id

    params = [Param(k, str(v)) for k, v in run.data.params.items()]
    for batch in chunks(params, 100):
        dst.log_batch(new_id, params=batch)

    metrics = []
    for key in run.data.metrics:  # full history, not just the last value
        metrics += [Metric(m.key, m.value, m.timestamp, m.step) for m in src.get_metric_history(run.info.run_id, key)]
    for batch in chunks(metrics, 1000):
        dst.log_batch(new_id, metrics=batch)

    if src.list_artifacts(run.info.run_id):
        with tempfile.TemporaryDirectory() as tmp:
            local = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, dst_path=tmp,
                                                        tracking_uri=LOCAL_URI)
            dst.log_artifacts(new_id, local)

    dst.set_terminated(new_id, status=run.info.status, end_time=run.info.end_time)
    return new_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="rag-app", help="local experiment name")
    ap.add_argument("--target", default=os.getenv("MLFLOW_EXPERIMENT_NAME", "/Shared/rag-app"),
                    help="Databricks experiment path")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.target.startswith("/"):
        raise SystemExit(f"--target must be a Databricks workspace path like /Shared/rag-app (got {args.target!r})")

    src, dst = MlflowClient(tracking_uri=LOCAL_URI), MlflowClient(tracking_uri=TARGET_URI)

    src_exp = src.get_experiment_by_name(args.source)
    if src_exp is None:
        raise SystemExit(f"No local experiment named {args.source!r} in {LOCAL_URI}")
    runs = src.search_runs([src_exp.experiment_id], order_by=["attributes.start_time ASC"], max_results=5000)
    print(f"Source : {LOCAL_URI}  experiment {args.source!r}: {len(runs)} runs")
    print(f"Target : Databricks  experiment {args.target!r}")

    dst_exp_id = get_or_create_experiment(dst, args.target)
    mapping = already_migrated(dst, dst_exp_id)
    todo = [r for r in runs if r.info.run_id not in mapping]
    print(f"Already copied: {len(mapping)} | to copy: {len(todo)}")

    if args.dry_run:
        for r in todo:
            print(f"  would copy {r.info.run_name:<28} {r.info.run_id}  stage={r.data.tags.get('stage', '-'):<10} "
                  f"phase={r.data.tags.get('phase', '-')}")
        return

    failed = []
    for n, run in enumerate(todo, 1):
        try:
            mapping[run.info.run_id] = copy_run(src, dst, run, dst_exp_id)
            print(f"[{n}/{len(todo)}] {run.info.run_name} -> {mapping[run.info.run_id]}")
        except Exception as e:
            failed.append(run.info.run_id)
            print(f"[{n}/{len(todo)}] FAILED {run.info.run_name}: {type(e).__name__}: {e}")

    MAP_PATH.write_text(json.dumps(mapping, indent=2))

    # point historical_runs.json at the new ids (backup of the old file kept)
    if HISTORY_PATH.exists():
        history = json.loads(HISTORY_PATH.read_text())
        HISTORY_PATH.with_name("historical_runs.local.json").write_text(json.dumps(history, indent=4))
        for h in history:
            h["run_id"] = mapping.get(h["run_id"], h["run_id"])
        HISTORY_PATH.write_text(json.dumps(history, indent=4))

    # verify
    copied = already_migrated(dst, dst_exp_id)
    champions = dst.search_runs([dst_exp_id], filter_string="tags.stage = 'champion'")
    print(f"\nCopied runs on Databricks: {len(copied)}/{len(runs)} | failed: {len(failed)}")
    print(f"Champions on Databricks  : {len(champions)} " + ("OK" if len(champions) == 1 else "<- expected exactly 1"))
    print(f"Old -> new id map        : {MAP_PATH.name}")


if __name__ == "__main__":
    main()