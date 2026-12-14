"""Regression gate: does the challenger drop below the champion beyond noise?

For every score metric:

    lower_bound = champion_value - MULTIPLIER * noise_std
    PASS if challenger_value >= lower_bound      (a smaller drop is just run-to-run noise)

Needs:
  * a run tagged stage=champion   (uv run python utils/mlflow_utils.py --set-champion <run_id>)
  * a run tagged stage=challenger (every execute_experiment_pipeline.py run)
  * thresholds.json with noise_thresholds (uv run python utils/compute_thresholds.py)

    uv run pytest tests/test_regression.py -v
If it fails:  uv run python utils/mlflow_utils.py --reject
"""
import json
from pathlib import Path

import pytest

from utils.mlflow_utils import CHALLENGER, CHAMPION, SCORE_METRICS, get_metrics_from_stage, setup_mlflow

ROOT_DIR = Path(__file__).resolve().parent.parent
THRESHOLDS_PATH = ROOT_DIR / "thresholds.json"
MULTIPLIER = 2


def load_noise_thresholds() -> dict:
    if not THRESHOLDS_PATH.exists():
        pytest.exit("thresholds.json not found - run: uv run python utils/compute_thresholds.py", returncode=2)
    noise = json.loads(THRESHOLDS_PATH.read_text()).get("noise_thresholds")
    if not noise:
        pytest.exit("thresholds.json has no noise_thresholds - do 2+ runs of the same config, "
                    "then run utils/compute_thresholds.py", returncode=2)
    return noise


def load_stage_metrics(stage: str, experiment_id: str) -> dict:
    try:
        metrics = get_metrics_from_stage(stage, experiment_id)
    except RuntimeError as e:  # 0 or several runs with that tag
        pytest.exit(str(e), returncode=2)
    return {k: v for k, v in metrics.items() if k in SCORE_METRICS}


experiment_id = setup_mlflow()
noise_thresholds = load_noise_thresholds()
champion_metrics = load_stage_metrics(CHAMPION, experiment_id)
challenger_metrics = load_stage_metrics(CHALLENGER, experiment_id)


def test_same_metrics():
    assert set(champion_metrics) == set(challenger_metrics), (
        f"champion and challenger logged different metrics: "
        f"only champion={set(champion_metrics) - set(challenger_metrics)}, "
        f"only challenger={set(challenger_metrics) - set(champion_metrics)}")


@pytest.mark.parametrize("metric", sorted(SCORE_METRICS))
def test_no_regression(metric: str):
    if metric not in champion_metrics or metric not in challenger_metrics:
        pytest.skip(f"{metric!r} missing from champion or challenger")
    if metric not in noise_thresholds:
        pytest.fail(f"no noise threshold for {metric!r}; re-run utils/compute_thresholds.py")

    champion = champion_metrics[metric]
    challenger = challenger_metrics[metric]
    allowed_drop = MULTIPLIER * noise_thresholds[metric]
    lower_bound = champion - allowed_drop

    assert challenger >= lower_bound, (
        f"{metric} REGRESSED: challenger={challenger:.4f} < champion={champion:.4f} "
        f"- {MULTIPLIER} x noise({noise_thresholds[metric]:.4f}) = {lower_bound:.4f}")
