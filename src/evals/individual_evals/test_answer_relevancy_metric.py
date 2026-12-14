"""Standalone check of one metric on a sample test case.

    uv run python src/evals/individual_evals/test_answer_relevancy_metric.py
"""
from deepeval.test_case.llm_test_case import LLMTestCase

from evals.metrics import answer_relevancy

TEST_CASE = LLMTestCase(
    input="What is boosting in machine learning and how does it work?",
    actual_output=("Boosting is an ensemble technique that combines multiple weak learners to form a strong learner. "
                   "It trains models sequentially, where each new model focuses on correcting the errors made by the "
                   "previous ones. AdaBoost was one of the first popular boosting algorithms. Random Forests, on the "
                   "other hand, build trees independently and average their results. Gradient Boosting uses gradient "
                   "descent to minimize a loss function when adding new learners."),
)


def main():
    metric = answer_relevancy(verbose=True)
    metric.measure(test_case=TEST_CASE)
    print(f"\n{getattr(metric, 'name', None) or type(metric).__name__}: "
          f"score={metric.score:.3f}  passed={metric.is_successful()}\nreason: {metric.reason}")
    return metric


if __name__ == "__main__":
    main()
