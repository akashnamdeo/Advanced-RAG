"""Standalone check of one metric on a sample test case.

    uv run python src/evals/individual_evals/simple_explanation_metric.py
"""
from deepeval.test_case.llm_test_case import LLMTestCase

from evals.metrics import simple_explanation

TEST_CASE = LLMTestCase(
    input="What is Linear Regression",
    actual_output=("Linear regression is a foundational supervised machine learning algorithm used to predict continuous "
                   "numerical values. It models the linear relationship between a dependent (target) variable and one or "
                   "more independent (input) variables by fitting the best possible straight line to the data"),
)


def main():
    metric = simple_explanation(verbose=True)
    metric.measure(test_case=TEST_CASE)
    print(f"\n{getattr(metric, 'name', None) or type(metric).__name__}: "
          f"score={metric.score:.3f}  passed={metric.is_successful()}\nreason: {metric.reason}")
    return metric


if __name__ == "__main__":
    main()
