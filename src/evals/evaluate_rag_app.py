"""Run ALL 7 metrics together on the evaluation dataset.

Metrics:
    Contextual Recall, Contextual Precision, Contextual Relevancy,
    Faithfulness, Answer Relevancy, answer correctness, simple explanation

    uv run python src/evals/evaluate_rag_app.py             # whole dataset
    uv run python src/evals/evaluate_rag_app.py --limit 2   # first 2 test cases (cheap trial)

Input : data/evaluation/eval_dataset/<evaluation_dataset_filename>.json
        (made by src/evals/generate_eval_dataset.py)
Output: reports/evaluation_results/ (DeepEval results), reports/evaluation_report/ (markdown report),
        reports/metrics_summary.json (average score + pass rate per metric)
"""
import argparse
import json

from deepeval.evaluate import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig
from deepeval.test_case.llm_test_case import LLMTestCase

from app.clients import (
    PROJECT_ROOT,
    params_config_evaluation as eval_params,
    params_config_evaluation_dataset as ds_params,
)
from evals.metrics import all_metrics

EVAL_PATH = (PROJECT_ROOT / "data" / "evaluation" / "eval_dataset" / ds_params.evaluation_dataset_filename).with_suffix(".json")
REPORTS_DIR = PROJECT_ROOT / "reports"


def load_test_cases(limit: int | None) -> list[LLMTestCase]:
    if not EVAL_PATH.exists():
        raise FileNotFoundError(f"No evaluation dataset at {EVAL_PATH}; run src/evals/generate_eval_dataset.py first")
    rows = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    if limit:
        rows = rows[:limit]
    return [
        LLMTestCase(
            input=r["input"],
            actual_output=r["actual_output"],
            expected_output=r["expected_output"],
            retrieval_context=r["retrieval_context"],
            context=r.get("context") or None,
        )
        for r in rows
    ]


def summarise(result) -> dict:
    scores: dict[str, list[float]] = {}
    passes: dict[str, list[bool]] = {}
    for tr in result.test_results:
        for md in tr.metrics_data or []:
            if md.score is None:
                continue
            scores.setdefault(md.name, []).append(md.score)
            passes.setdefault(md.name, []).append(bool(md.success))
    return {
        name: {
            "mean_score": round(sum(v) / len(v), 4),
            "pass_rate": round(sum(passes[name]) / len(passes[name]), 4),
            "n": len(v),
        }
        for name, v in scores.items()
    }


def evaluate_app(limit: int | None = None) -> dict:
    test_cases = load_test_cases(limit)
    print(f"Evaluating {len(test_cases)} test cases on 7 metrics with judge {eval_params.judge_llm} ...")

    result = evaluate(
        test_cases=test_cases,
        metrics=all_metrics(),
        async_config=AsyncConfig(throttle_value=eval_params.async_config.throttle_value,
                                 max_concurrent=eval_params.async_config.max_concurrent),
        display_config=DisplayConfig(results_folder=(REPORTS_DIR / eval_params.display_config.results_dir).as_posix(),
                                     file_type="md",
                                     file_output_dir=(REPORTS_DIR / eval_params.display_config.report_dir).as_posix()),
        # DeepEval's result cache needs pywin32 on Windows; without it the cache is None and
        # writing to it crashes the run. Caching only saves re-scoring identical cases, so turn it off.
        cache_config=CacheConfig(write_cache=False, use_cache=False),
        # a single metric error (e.g. one bad judge reply) is recorded, not fatal to the whole run
        error_config=ErrorConfig(ignore_errors=True),
    )

    summary = summarise(result)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{'metric':<30} {'mean':>7} {'pass rate':>10}")
    for name, s in summary.items():
        print(f"{name:<30} {s['mean_score']:>7.3f} {s['pass_rate']:>10.0%}")
    print(f"\nsummary -> {REPORTS_DIR / 'metrics_summary.json'}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N test cases")
    evaluate_app(ap.parse_args().limit)
