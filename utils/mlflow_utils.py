"""MLflow helpers for the experiment pipeline and promotion gates.

Where runs are stored is set in .env:
    MLFLOW_TRACKING_URI     unset  -> local store in the project root:
                                      mlflow.db (runs, params, metrics, tags) + mlartifacts/ (artifacts)
                            databricks -> Databricks-hosted MLflow (uses DATABRICKS_HOST + DATABRICKS_TOKEN)
                            http(s)://... -> any other MLflow tracking server
    MLFLOW_EXPERIMENT_NAME  default "rag-app"; on Databricks it must be a workspace path,
                            e.g. /Shared/rag-app

Champion / challenger tag scheme (one tag key `stage` per run):
    champion    the current best configuration (exactly one)
    challenger  the newest run, waiting to be compared with the champion (at most one)
    archived    a former champion that was beaten

CLI (from the project root):
    uv run python utils/mlflow_utils.py                          # show champion / challenger
    uv run python utils/mlflow_utils.py --set-champion <run_id>  # bootstrap the first champion
    uv run python utils/mlflow_utils.py --promote                # challenger -> champion, old champion -> archived
    uv run python utils/mlflow_utils.py --reject                 # drop the challenger tag
UI:
    local      uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
    Databricks Experiments page of the workspace
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from dotenv import load_dotenv
from mlflow.exceptions import MlflowException

ROOT_DIR = Path(__file__).resolve().parent.parent
JSON_FILE_PATH = ROOT_DIR / "historical_runs.json"
ARTIFACT_ROOT = ROOT_DIR / "mlartifacts"
LOCAL_TRACKING_URI = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"
DEFAULT_EXPERIMENT_NAME = "rag-app"

# every entry point (pipeline, CLI, tests, thresholds) must see the same MLflow settings
load_dotenv(ROOT_DIR / ".env")


def tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI") or LOCAL_TRACKING_URI


def experiment_name() -> str:
    return os.getenv("MLFLOW_EXPERIMENT_NAME") or DEFAULT_EXPERIMENT_NAME


def is_local(uri: str) -> bool:
    return uri.startswith(("sqlite:", "file:")) or "://" not in uri and uri != "databricks"

STAGE_TAG = "stage"
CHAMPION = "champion"
CHALLENGER = "challenger"
ARCHIVED = "archived"


# ---------------------------------------------------------------- setup
def setup_mlflow(name: str | None = None) -> str:
    """Connect to the configured tracking server; create the experiment if needed. Returns its id."""
    uri, name = tracking_uri(), name or experiment_name()
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        if is_local(uri):
            ARTIFACT_ROOT.mkdir(exist_ok=True)
            experiment_id = mlflow.create_experiment(name, artifact_location=ARTIFACT_ROOT.as_uri())
        else:  # remote servers (Databricks, ...) manage artifact storage themselves
            experiment_id = mlflow.create_experiment(name)
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(name)
    return experiment_id


# ---------------------------------------------------------------- run history
def log_run_info(run_id: str, run_name: str) -> None:
    """Append a run to historical_runs.json (simple local log of every experiment)."""
    historical_runs = json.loads(JSON_FILE_PATH.read_text()) if JSON_FILE_PATH.exists() else []
    historical_runs.append({"run_id": run_id, "run_name": run_name})
    JSON_FILE_PATH.write_text(json.dumps(historical_runs, indent=4))


def get_metrics_from_runs(tag_name: str, experiment_id: str) -> list[dict]:
    """Metrics of every run tagged phase=<tag_name> (noise_threshold / historical_threshold)."""
    runs = mlflow.search_runs(experiment_ids=[experiment_id],
                              filter_string=f"tags.phase = '{tag_name}'", output_format="list")
    return [run.data.metrics for run in runs]


def get_run_info(run_id: str) -> dict:
    return mlflow.get_run(run_id).data.metrics


# ---------------------------------------------------------------- phase tags (thresholds)
# phase=noise_threshold       same config as the previous run  -> measures run-to-run noise
# phase=historical_threshold  config changed since the previous run (or first run)
PHASE_TAG = "phase"
NOISE_PHASE = "noise_threshold"
HISTORICAL_PHASE = "historical_threshold"
CONFIG_HASH_TAG = "config_hash"

# metrics that are real quality scores (std dev is taken over these only)
SCORE_METRICS = ("Contextual Recall", "Contextual Precision", "Contextual Relevancy", "Faithfulness",
                 "Answer Relevancy", "answer correctness", "simple explanation")


def _stringify(params: dict) -> dict:
    # MLflow stores params as strings; compare/hash in the same form
    return {k: str(v) for k, v in params.items()}


def config_fingerprint(flat_params: dict, goldens_path: Path) -> str:
    """Hash of everything that makes two runs 'the same experiment':
    all params.yaml values (+ .env overrides, prompt version, goldens limit) and the goldens file."""
    payload = {"params": _stringify(flat_params),
               "goldens_sha": hashlib.sha256(Path(goldens_path).read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def latest_run(experiment_id: str):
    runs = mlflow.search_runs(experiment_ids=[experiment_id], order_by=["attributes.start_time DESC"],
                              max_results=1, output_format="list")
    return runs[0] if runs else None


def backfill_fingerprint(run, flat_params: dict, fingerprint: str) -> bool:
    """A run from before fingerprints existed: if its logged params equal the current ones,
    give it the current fingerprint (assumes the goldens file is unchanged) and phase=historical."""
    if run is None or CONFIG_HASH_TAG in run.data.tags:
        return False
    logged = run.data.params
    if any(logged.get(k) != v for k, v in _stringify(flat_params).items()):
        return False
    client = MlflowClient()
    client.set_tag(run.info.run_id, CONFIG_HASH_TAG, fingerprint)
    client.set_tag(run.info.run_id, PHASE_TAG, run.data.tags.get(PHASE_TAG, HISTORICAL_PHASE))
    return True


def decide_phase(experiment_id: str, flat_params: dict, fingerprint: str) -> tuple[str, str | None]:
    """noise_threshold if the previous run had the same fingerprint, else historical_threshold.
    Returns (phase, previous run id)."""
    prev = latest_run(experiment_id)
    if prev is None:
        return HISTORICAL_PHASE, None
    backfill_fingerprint(prev, flat_params, fingerprint)
    prev = mlflow.get_run(prev.info.run_id)  # re-read tags after a possible backfill
    same = prev.data.tags.get(CONFIG_HASH_TAG) == fingerprint
    return (NOISE_PHASE if same else HISTORICAL_PHASE), prev.info.run_id


# ---------------------------------------------------------------- stage tags
def find_runs_by_stage(stage_name: str, experiment_id: str) -> list:
    """Every run currently tagged stage=<stage_name>."""
    return mlflow.search_runs(experiment_ids=[experiment_id],
                              filter_string=f"tags.{STAGE_TAG} = '{stage_name}'", output_format="list")


def get_run_by_stage(stage_name: str, experiment_id: str):
    """The single run tagged stage=<stage_name>; raises unless exactly one exists."""
    runs = find_runs_by_stage(stage_name, experiment_id)
    if len(runs) != 1:
        raise RuntimeError(
            f"Expected exactly 1 run tagged {STAGE_TAG}={stage_name!r}, found {len(runs)}. "
            f"Bootstrap the champion with --set-champion <run_id>, or clear stray challengers with --reject.")
    return runs[0]


def get_metrics_from_stage(stage_name: str, experiment_id: str) -> dict:
    return get_run_by_stage(stage_name, experiment_id).data.metrics


def set_stage(run_id: str, stage_name: str) -> None:
    MlflowClient().set_tag(run_id, STAGE_TAG, stage_name)


def clear_stage(run_id: str) -> None:
    try:
        MlflowClient().delete_tag(run_id, STAGE_TAG)
    except MlflowException:
        pass  # tag already absent


def demote_stale_challengers(experiment_id: str) -> int:
    """Pre-flight for a new run: clear the stage tag off leftover challengers. Returns count cleared."""
    stale = find_runs_by_stage(CHALLENGER, experiment_id)
    for run in stale:
        clear_stage(run.info.run_id)
    return len(stale)


def set_champion(run_id: str, experiment_id: str) -> None:
    """Bootstrap / override: make run_id the champion, archiving any current champion."""
    for run in find_runs_by_stage(CHAMPION, experiment_id):
        if run.info.run_id != run_id:
            set_stage(run.info.run_id, ARCHIVED)
    set_stage(run_id, CHAMPION)


def promote_challenger(experiment_id: str) -> tuple[str, str]:
    """Champion -> archived, challenger -> champion. Returns (old_champion_id, new_champion_id)."""
    champion = get_run_by_stage(CHAMPION, experiment_id)
    challenger = get_run_by_stage(CHALLENGER, experiment_id)
    set_stage(champion.info.run_id, ARCHIVED)
    set_stage(challenger.info.run_id, CHAMPION)
    if len(find_runs_by_stage(CHAMPION, experiment_id)) != 1:
        raise RuntimeError("Post-promotion invariant broken: champion count != 1. Check the MLflow UI.")
    return champion.info.run_id, challenger.info.run_id


def reject_challenger(experiment_id: str) -> str:
    """Clear the stage tag off the current challenger; champion untouched. Returns the run id."""
    challenger = get_run_by_stage(CHALLENGER, experiment_id)
    clear_stage(challenger.info.run_id)
    return challenger.info.run_id


# ---------------------------------------------------------------- CLI
def _describe(run) -> str:
    m = run.data.metrics
    scores = ", ".join(f"{k}={v:.2f}" for k, v in sorted(m.items()) if not k.endswith("pass rate"))
    return f"{run.info.run_name} ({run.info.run_id})  prompt v{run.data.tags.get('prompt_version', '?')}\n    {scores}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Inspect / change champion-challenger tags in local MLflow")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--set-champion", metavar="RUN_ID")
    g.add_argument("--promote", action="store_true")
    g.add_argument("--reject", action="store_true")
    args = ap.parse_args()

    exp_id = setup_mlflow()
    if args.set_champion:
        set_champion(args.set_champion, exp_id)
        print(f"champion = {args.set_champion}")
    elif args.promote:
        old, new = promote_challenger(exp_id)
        print(f"promoted {new} to champion; {old} archived")
    elif args.reject:
        print(f"rejected challenger {reject_challenger(exp_id)}")

    for stage in (CHAMPION, CHALLENGER):
        runs = find_runs_by_stage(stage, exp_id)
        print(f"\n{stage.upper()}: " + ("none" if not runs else ""))
        for r in runs:
            print("  " + _describe(r))
