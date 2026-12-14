"""Standalone check of one metric on a sample test case.

    uv run python src/evals/individual_evals/answer_correctness_metric.py
"""
from deepeval.test_case.llm_test_case import LLMTestCase

from evals.metrics import answer_correctness

TEST_CASE = LLMTestCase(
    input="How does bagging work?",
    expected_output=("Bagging trains separate models on bootstrap samples (random sampling with replacement) and "
                     "combines them: majority vote for classification, averaging for regression. It reduces variance."),
    actual_output=("Bagging builds many bootstrap samples, trains one model per sample, and averages their predictions "
                   "for regression or takes a majority vote for classification, which lowers variance."),
    retrieval_context=[
        "Bagging creates multiple bootstrap samples from the training dataset — each sample is drawn randomly with replacement.",
        "In bagging, an independent model is trained on each bootstrap sample. For regression tasks, the final output is the average of all individual model predictions.",
    ],
)


def main():
    metric = answer_correctness(verbose=True)
    metric.measure(test_case=TEST_CASE)
    print(f"\n{getattr(metric, 'name', None) or type(metric).__name__}: "
          f"score={metric.score:.3f}  passed={metric.is_successful()}\nreason: {metric.reason}")
    return metric


if __name__ == "__main__":
    main()
