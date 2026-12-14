"""Run all 7 individual metric checks on their sample test cases, one after another.

    uv run python src/evals/individual_evals/run_all_samples.py

Quick, cheap sanity check (7 sample cases, ~20-30 gpt-4o-mini calls) that the
judge and every metric work before running the full evaluation.
"""
from evals.individual_evals import (
    test_recall_metric,
    test_precision_metric,
    test_relevancy_metric,
    test_faithfulness_metric,
    test_answer_relevancy_metric,
    answer_correctness_metric,
    simple_explanation_metric,
)

CHECKS = [
    ("Contextual Recall", test_recall_metric),
    ("Contextual Precision", test_precision_metric),
    ("Contextual Relevancy", test_relevancy_metric),
    ("Faithfulness", test_faithfulness_metric),
    ("Answer Relevancy", test_answer_relevancy_metric),
    ("answer correctness", answer_correctness_metric),
    ("simple explanation", simple_explanation_metric),
]


def main():
    results = []
    for name, module in CHECKS:
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        try:
            metric = module.main()
            results.append((name, f"{metric.score:.3f}", "PASS" if metric.is_successful() else "FAIL"))
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}")
            results.append((name, "-", f"ERROR ({type(e).__name__})"))

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for name, score, status in results:
        print(f"{name:<24} {score:>7}  {status}")


if __name__ == "__main__":
    main()
