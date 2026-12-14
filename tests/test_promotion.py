"""Promotion gate: is the challenger BETTER than the champion?

Majority-vote promotion gate. For each score metric:
    delta     = challenger - champion
    tolerance = MULTIPLIER * noise_std
    BETTER  if delta >= 0
    NOISE   if -tolerance <= delta < 0     (slightly lower, but within noise)
    FAIL    if delta < -tolerance          (real regression)

The challenger is promoted only if
    1. no metric is FAIL, and
    2. at least MIN_METRICS_TO_PASS of the 7 metrics are BETTER (>= champion).
(MIN_METRICS_TO_PASS below sets how many of the 7 must be better or equal.)

    uv run pytest tests/test_promotion.py -v
Both gates pass ->  uv run python utils/mlflow_utils.py --promote
A gate fails    ->  uv run python utils/mlflow_utils.py --reject
"""
import json
from pathlib import Path

import pytest

from utils.mlflow_utils import CHALLENGER, CHAMPION, SCORE_METRICS, get_metrics_from_stage, setup_mlflow

ROOT_DIR = Path(__file__).resolve().parent.parent
THRESHOLDS_PATH = ROOT_DIR / "thresholds.json"
MULTIPLIER = 2
MIN_METRICS_TO_PASS = 4


def load_noise_thresholds() -> dict:
    if not THRESHOLDS_PATH.exists():
        pytest.exit("thresholds.json not found - run: uv run python utils/compute_thresholds.py", returncode=2)
    noise = json.loads(THRESHOLDS_PATH.read_text()).get("noise_thresholds")
    if not noise:
        pytest.exit("thresholds.json has no noise_thresholds - run utils/compute_thresholds.py", returncode=2)
    return noise


def load_stage_metrics(stage: str, experiment_id: str) -> dict:
    try:
        metrics = get_metrics_from_stage(stage, experiment_id)
    except RuntimeError as e:
        pytest.exit(str(e), returncode=2)
    return {k: v for k, v in metrics.items() if k in SCORE_METRICS}


experiment_id = setup_mlflow()
noise_thresholds = load_noise_thresholds()
champion_metrics = load_stage_metrics(CHAMPION, experiment_id)
challenger_metrics = load_stage_metrics(CHALLENGER, experiment_id)


def test_same_metrics():
    assert set(champion_metrics) == set(challenger_metrics), "champion and challenger logged different metrics"


def test_promotion_majority_vote():
    metrics = sorted(set(champion_metrics) & set(challenger_metrics))
    better, breaches, lines = 0, [], []

    for metric in metrics:
        champion = champion_metrics[metric]
        challenger = challenger_metrics[metric]
        tolerance = MULTIPLIER * noise_thresholds.get(metric, 0.0)
        delta = challenger - champion

        if delta >= 0:
            status = "BETTER"
            better += 1
        elif delta >= -tolerance:
            status = "NOISE"
        else:
            status = "FAIL"
            breaches.append(metric)
        lines.append(f"  [{status:<6}] {metric:<22} challenger={challenger:.4f} champion={champion:.4f} "
                     f"delta={delta:+.4f} tolerance=+/-{tolerance:.4f}")

    detail = "\n".join(lines)
    print(f"\n{better}/{len(metrics)} metrics better or equal (need {MIN_METRICS_TO_PASS})\n{detail}")

    assert not breaches, (f"Promotion gate failed: {breaches} regressed beyond noise tolerance.\n{detail}")
    assert better >= MIN_METRICS_TO_PASS, (
        f"Promotion gate failed: only {better}/{len(metrics)} metrics better or equal "
        f"(need {MIN_METRICS_TO_PASS}).\n{detail}")
