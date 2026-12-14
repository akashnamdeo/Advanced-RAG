"""The 7 RAG evaluation metrics.

Retrieval:   Contextual Recall, Contextual Precision, Contextual Relevancy
Generation:  Faithfulness, Answer Relevancy
Custom GEval: answer correctness, simple explanation

All use the shared gpt-4o-mini judge (src/evals/judge.py). Metric names are
used as MLflow metric keys and thresholds.json keys, so keep them stable.
"""
from deepeval.metrics import (
    GEval,
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case.llm_test_case import SingleTurnParams

from evals.judge import get_judge


def contextual_recall(model=None, verbose=False):
    # needs: input, expected_output, retrieval_context
    return ContextualRecallMetric(model=model or get_judge(), verbose_mode=verbose)


def contextual_precision(model=None, verbose=False):
    # needs: input, expected_output, retrieval_context
    return ContextualPrecisionMetric(model=model or get_judge(), verbose_mode=verbose)


def contextual_relevancy(model=None, verbose=False):
    # needs: input, retrieval_context
    return ContextualRelevancyMetric(model=model or get_judge(), verbose_mode=verbose)


def faithfulness(model=None, verbose=False):
    # needs: input, actual_output, retrieval_context
    return FaithfulnessMetric(model=model or get_judge(), verbose_mode=verbose)


def answer_relevancy(model=None, verbose=False):
    # needs: input, actual_output
    return AnswerRelevancyMetric(model=model or get_judge(), verbose_mode=verbose)


def answer_correctness(model=None, verbose=False):
    # needs: input, expected_output, actual_output, retrieval_context
    return GEval(
        name="answer correctness",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        evaluation_steps=[
            "Identify the PRIMARY thing 'Input' asks for (its central question), separately "
            "from any secondary elaboration it invites.",
            "Build the list of 'key facts': claims in 'Expected Output' that answer 'Input' AND "
            "for which you can point to a specific supporting sentence in 'Retrieval Context'. "
            "If you cannot locate a supporting sentence in 'Retrieval Context' for a claim in "
            "'Expected Output', it is NOT a key fact: the system could not have known it, so "
            "its absence from 'Actual Output' — including an explicit 'I don't know' or 'the "
            "context does not say' about it — is never an omission or an error and must not "
            "lower the score.",
            "'Retrieval Context' outranks 'Expected Output' as the standard for the primary "
            "answer. If 'Expected Output' frames the central answer in a way that 'Retrieval "
            "Context' does not support, judge 'Actual Output' against the retrieval-supported "
            "framing instead. A statement faithful to 'Retrieval Context' that conflicts only "
            "with an unsupported generalisation in 'Expected Output' is at most a minor "
            "imprecision (7-8 band), never a contradiction.",
            "For each key fact, check whether 'Actual Output' conveys it, contradicts it "
            "(opposite claim, wrong name or number, reversed cause and effect), or omits it.",
            "Judge contradictions against BOTH 'Expected Output' and 'Retrieval Context'. If "
            "'Actual Output' diverges from a nuance in 'Expected Output' but stays consistent "
            "with 'Retrieval Context', that is NOT a contradiction.",
            "Extra claims in 'Actual Output' count against it ONLY if they contradict "
            "'Retrieval Context' or 'Expected Output', or are clearly false. Extra grounded or "
            "plausible-uncontradicted detail must not lower the score.",
            "Do not penalise differences in wording, ordering, formatting, length, or structure.",
            "Rank issues by severity: contradicting a key fact is most serious; failing to "
            "convey a key fact that answers the PRIMARY question is next; omitting or slightly "
            "misstating a secondary detail is minor (7-8 band).",
            "Pick the rubric band for the most severe real issue found; within that band, "
            "score at the top when the rest of the answer is accurate.",
        ],
        rubric=[
            Rubric(score_range=(0, 3), expected_outcome="The main claim is absent or contradicted, OR a key fact on a topic 'Input' directly asks about is contradicted, OR several key facts are wrong."),
            Rubric(score_range=(4, 6), expected_outcome="Every key fact addressed is correct, but a key fact answering the PRIMARY question (and supported by 'Retrieval Context') is missing, OR an added claim contradicts 'Retrieval Context'."),
            Rubric(score_range=(7, 8), expected_outcome="Every key fact answering the primary question is correct and nothing contradicts 'Retrieval Context'; at most one secondary detail is missing or slightly imprecise."),
            Rubric(score_range=(9, 10), expected_outcome="Every key fact 'Input' primarily asks for and 'Retrieval Context' supports is conveyed correctly, with no contradiction and no clearly false statement. Wording, length, format and extra grounded detail may differ freely."),
        ],
        model=model or get_judge(),
        verbose_mode=verbose,
    )


def simple_explanation(model=None, verbose=False):
    # needs: input, actual_output
    # Audience: technical readers of research papers.
    return GEval(
        name="simple explanation",
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        evaluation_steps=[
            "Read 'Input' to see what was asked and which terms the asker already uses. Read "
            "'Actual Output' as an ML engineer or graduate student who has NOT read the paper: "
            "comfortable with standard ML/AI vocabulary but new to this paper's specifics.",
            "Find the OPAQUE JARGON in 'Actual Output': terms that reader would still not "
            "understand. These do NOT count and must not lower the score: (a) any term already "
            "used in 'Input'; (b) ordinary English and descriptive phrases; (c) standard ML/AI "
            "vocabulary (e.g. 'model', 'training', 'fine-tuning', 'embedding', 'transformer', "
            "'quantization', 'accuracy', 'F1', 'baseline', 'retrieval', 'token', 'latency'); "
            "(d) proper nouns, method names and dataset names.",
            "For each piece of opaque jargon, check whether it is avoided, replaced with plain "
            "language, or made clear from context the first time it is used.",
            "Judge structure: short sentences, bullets, concrete examples and step-by-step "
            "breakdowns help; long nested sentences and dense paragraphs hurt.",
            "Judge only readability, not factual accuracy (scored separately). Do not reward "
            "simplicity achieved by omitting parts of what 'Input' asked for.",
            "Decide how much effort the reader needs to follow 'Actual Output' and pick the band.",
        ],
        rubric=[
            Rubric(score_range=(0, 2), expected_outcome="Dense with unhandled opaque jargon or convoluted sentences; the reader cannot follow it."),
            Rubric(score_range=(3, 5), expected_outcome="Three or more opaque terms left unhandled, or tangled structure; the reader follows only parts."),
            Rubric(score_range=(6, 8), expected_outcome="An opaque term essential to the main point is left unhandled and genuinely impedes understanding, or the structure is dense; real extra effort needed."),
            Rubric(score_range=(9, 10), expected_outcome="Well organised and any unhandled terms are non-opaque to this reader or inessential; the reader can follow it start to finish."),
        ],
        model=model or get_judge(),
        verbose_mode=verbose,
    )


def all_metrics(model=None, verbose=False) -> list:
    """All 7 metrics, sharing one judge instance."""
    model = model or get_judge()
    return [
        contextual_recall(model, verbose),
        contextual_precision(model, verbose),
        contextual_relevancy(model, verbose),
        faithfulness(model, verbose),
        answer_relevancy(model, verbose),
        answer_correctness(model, verbose),
        simple_explanation(model, verbose),
    ]
