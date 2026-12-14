"""Standalone check of one metric on a sample test case.

    uv run python src/evals/individual_evals/test_precision_metric.py
"""
from deepeval.test_case.llm_test_case import LLMTestCase

from evals.metrics import contextual_precision

TEST_CASE = LLMTestCase(
    input="What is linear regression?",
    expected_output=("Linear regression is a supervised learning algorithm that models the relationship "
                     "between a dependent variable and one or more independent variables by fitting a "
                     "straight line to the data, typically using least squares to minimize the error."),
    actual_output="",
    retrieval_context=[
        "Linear regression assumes a linear relationship between input features and the target variable, and fits a line by minimizing sum of squared residuals.",
        "In linear regression, the model estimates coefficients (slope and intercept) that best fit the training data using the least squares method.",
        "Linear regression is a foundational supervised learning technique used to predict a continuous dependent variable from one or more independent variables.",
        "Logistic regression is used for classification tasks, not regression, despite the name.",
        "Decision trees split data based on feature thresholds to minimize impurity at each node.",
    ],
)


def main():
    metric = contextual_precision(verbose=True)
    metric.measure(test_case=TEST_CASE)
    print(f"\n{getattr(metric, 'name', None) or type(metric).__name__}: "
          f"score={metric.score:.3f}  passed={metric.is_successful()}\nreason: {metric.reason}")
    return metric


if __name__ == "__main__":
    main()
