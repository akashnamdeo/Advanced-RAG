"""Standalone check of one metric on a sample test case.

    uv run python src/evals/individual_evals/test_recall_metric.py
"""
from deepeval.test_case.llm_test_case import LLMTestCase

from evals.metrics import contextual_recall

TEST_CASE = LLMTestCase(
    input="How does bagging work?",
    expected_output=("Bagging, short for bootstrap aggregating, works by creating multiple subsets of the "
                     "training data through random sampling with replacement. A separate model is trained "
                     "on each subset independently. For classification, the final prediction is made by "
                     "majority voting across all models. For regression, the predictions are averaged. "
                     "This process reduces variance and helps prevent overfitting."),
    actual_output="",
    retrieval_context=[
        "Bagging creates multiple bootstrap samples from the training dataset — each sample is drawn randomly with replacement, meaning some data points may appear multiple times while others may be left out.",
        "In bagging, an independent model is trained on each bootstrap sample. For regression tasks, the final output is the average of all individual model predictions.",
        "Random forests are an extension of bagging that also introduces random feature selection at each split, in addition to bootstrap sampling.",
    ],
)


def main():
    metric = contextual_recall(verbose=True)
    metric.measure(test_case=TEST_CASE)
    print(f"\n{getattr(metric, 'name', None) or type(metric).__name__}: "
          f"score={metric.score:.3f}  passed={metric.is_successful()}\nreason: {metric.reason}")
    return metric


if __name__ == "__main__":
    main()
