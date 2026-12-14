"""Compute metric std devs from local MLflow runs and save them to thresholds.json.

noise_thresholds       run-to-run noise: std dev of each metric across runs of the SAME
                       config. Runs are grouped by config_hash (the first run of a config,
                       tagged historical, counts too); each group with >= 2 runs gives a std
                       dev, and the noise threshold is the mean over those groups.
historical_thresholds  spread across config changes: std dev of each metric across runs
                       tagged phase=historical_threshold.

    uv run python utils/compute_thresholds.py            # both, saved to thresholds.json
    uv run python utils/compute_thresholds.py --show     # print per-config groups too
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from utils.mlflow_utils import (CONFIG_HASH_TAG, HISTORICAL_PHASE, PHASE_TAG, SCORE_METRICS,
                                setup_mlflow)
import mlflow

ROOT_DIR = Path(__file__).resolve().parent.parent
THRESH_PATH = ROOT_DIR / "thresholds.json"


def score_metrics(run) -> dict[str, float]:
    return {k: v for k, v in run.data.metrics.items() if k in SCORE_METRICS}


def std_per_metric(metric_dicts: list[dict[str, float]]) -> dict[str, float]:
    """Sample std dev (ddof=1) per metric, over metrics present in every run."""
    common = set.intersection(*(set(m) for m in metric_dicts))
    return {name: float(np.std([m[name] for m in metric_dicts], ddof=1)) for name in sorted(common)}


def noise_thresholds(runs, show=False) -> dict[str, float] | None:
    groups = defaultdict(list)
    for r in runs:
        if r.data.tags.get(CONFIG_HASH_TAG) and score_metrics(r):
            groups[r.data.tags[CONFIG_HASH_TAG]].append(r)
    group_stds = []
    for cfg, members in groups.items():
        if show:
            print(f"  config {cfg}: {len(members)} run(s)")
        if len(members) >= 2:
            group_stds.append(std_per_metric([score_metrics(r) for r in members]))
    if not group_stds:
        return None
    names = set.intersection(*(set(g) for g in group_stds))
    return {n: float(np.mean([g[n] for g in group_stds])) for n in sorted(names)}


def historical_thresholds(runs) -> dict[str, float] | None:
    hist = [score_metrics(r) for r in runs
            if r.data.tags.get(PHASE_TAG) == HISTORICAL_PHASE and score_metrics(r)]
    return std_per_metric(hist) if len(hist) >= 2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="print run counts per config")
    args = ap.parse_args()

    experiment_id = setup_mlflow()
    runs = mlflow.search_runs(experiment_ids=[experiment_id], output_format="list")
    phases = defaultdict(int)
    for r in runs:
        phases[r.data.tags.get(PHASE_TAG, "untagged")] += 1
    print(f"{len(runs)} runs: " + ", ".join(f"{k}={v}" for k, v in sorted(phases.items())))

    noise = noise_thresholds(runs, show=args.show)
    hist = historical_thresholds(runs)

    old = json.loads(THRESH_PATH.read_text()) if THRESH_PATH.exists() else {}
    result = {"noise_thresholds": noise if noise is not None else old.get("noise_thresholds"),
              "historical_thresholds": hist if hist is not None else old.get("historical_thresholds")}
    THRESH_PATH.write_text(json.dumps(result, indent=4))

    for label, values, need in (("noise", noise, "2+ runs of the same config"),
                                ("historical", hist, "2+ historical_threshold runs")):
        if values is None:
            print(f"\n{label}: not enough runs yet (need {need}); kept previous value")
        else:
            print(f"\n{label} std dev per metric:")
            for k, v in values.items():
                print(f"  {k:<24} {v:.4f}")
    print(f"\nsaved -> {THRESH_PATH}")


if __name__ == "__main__":
    main()
