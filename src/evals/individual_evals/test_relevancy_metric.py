"""Standalone check of one metric on a sample test case.

    uv run python src/evals/individual_evals/test_relevancy_metric.py
"""
from deepeval.test_case.llm_test_case import LLMTestCase

from evals.metrics import contextual_relevancy

TEST_CASE = LLMTestCase(
    input="How does the K-Nearest Neighbors (KNN) algorithm work?",
    actual_output="",
    retrieval_context=[
        "KNN is a non-parametric algorithm that classifies a data point based on the majority class among its K nearest neighbors in the feature space. It requires no training phase, since the entire dataset is stored and used at prediction time. This makes prediction slow for large datasets, since distance must be computed to every point.",
        "Choosing the right value of K is important — small K makes the model sensitive to noise, while large K smooths the decision boundary but may include points from other classes.",
        "Support Vector Machines find the optimal hyperplane that maximizes the margin between classes. KNN is often compared to SVMs as both are used for classification, but SVMs are parametric and build an explicit decision boundary during training, unlike KNN lazy learning approach.",
    ],
)


def main():
    metric = contextual_relevancy(verbose=True)
    metric.measure(test_case=TEST_CASE)
    print(f"\n{getattr(metric, 'name', None) or type(metric).__name__}: "
          f"score={metric.score:.3f}  passed={metric.is_successful()}\nreason: {metric.reason}")
    return metric


if __name__ == "__main__":
    main()
