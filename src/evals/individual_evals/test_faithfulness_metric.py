"""Standalone check of one metric on a sample test case.

    uv run python src/evals/individual_evals/test_faithfulness_metric.py
"""
from deepeval.test_case.llm_test_case import LLMTestCase

from evals.metrics import faithfulness

TEST_CASE = LLMTestCase(
    input="Explain how the k-Nearest Neighbors algorithm works, including how the value of k affects performance.",
    actual_output=("k-Nearest Neighbors is a non-parametric algorithm that can be used for classification and "
                   "regression tasks. It predicts the label of a query point by looking at the k closest training "
                   "points, usually measured using Euclidean distance, and taking a majority vote or average. Since "
                   "kNN does not learn an explicit model during training and just stores the data, it is often "
                   "referred to as a lazy learner. Choosing a very small value of k typically makes the model more "
                   "robust to noisy data. Feature scaling matters a lot for kNN since it relies on distance "
                   "calculations. kNN has a training time complexity of O(n log n) due to the tree structures used internally."),
    retrieval_context=[
        "k-Nearest Neighbors is a non-parametric, instance-based learning algorithm used for both classification and regression.",
        "It works by finding the k closest training examples to a query point, typically using Euclidean distance, and predicting based on majority vote (for classification) or averaging (for regression).",
        "The algorithm does not build an explicit model during training — it simply stores the training data, which is why it is called a lazy learner.",
        "The choice of k significantly affects performance: a small k makes the model sensitive to noise, while a large k can smooth out decision boundaries too much.",
        "Feature scaling is important for kNN because distance calculations are sensitive to the magnitude of feature values.",
    ],
)


def main():
    metric = faithfulness(verbose=True)
    metric.measure(test_case=TEST_CASE)
    print(f"\n{getattr(metric, 'name', None) or type(metric).__name__}: "
          f"score={metric.score:.3f}  passed={metric.is_successful()}\nreason: {metric.reason}")
    return metric


if __name__ == "__main__":
    main()
