"""Build the evaluation dataset: run the RAG app on every golden question.

For each golden in
the golden dataset (params.yaml: golden_dataset.output_dir / golden_dataset_filename) it calls the RAG chain (src/app/rag.py) and saves
a test case with:
    input             <- golden question
    expected_output   <- golden expected answer
    actual_output     <- RAG app's answer
    retrieval_context <- chunks the retriever returned (after contextual compression)
    context           <- the golden's source chunks (kept for reference)

    uv run python src/evals/generate_eval_dataset.py            # all goldens
    uv run python src/evals/generate_eval_dataset.py --limit 3  # first 3 only

Saved after every question; a re-run skips questions already answered
(use --fresh to redo all). Needs OPENAI_API_KEY, the Langfuse keys, the system prompt
in Langfuse (src/app/system_prompt_versioning.py) and the Chroma store in Embedding/.
Each question is traced in Langfuse with the tag 'eval-dataset'.
"""
import argparse
import json
from pathlib import Path

from app.clients import PROJECT_ROOT, logger, params_config_evaluation_dataset as ds_params
from app.rag_workflow import answer, flush  # evaluation = flow WITHOUT guardrails
from config.parameter_config import golden_dataset_path

GOLDENS_PATH = golden_dataset_path()
EVAL_DIR = PROJECT_ROOT / "data" / "evaluation" / "eval_dataset"
EVAL_PATH = (EVAL_DIR / ds_params.evaluation_dataset_filename).with_suffix(".json")


def generate_evaluation_dataset(fresh: bool = False, limit: int | None = None) -> Path:
    """Answer every golden with the RAG app; returns the dataset path.

    fresh=True regenerates every answer (needed when params.yaml or the prompt changed);
    fresh=False resumes, skipping questions already answered.
    """
    if not GOLDENS_PATH.exists():
        raise FileNotFoundError(f"No goldens at {GOLDENS_PATH}; run src/Golden/generate_goldens.py first")
    goldens = json.loads(GOLDENS_PATH.read_text(encoding="utf-8"))
    if limit:
        goldens = goldens[:limit]

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    test_cases = []
    if EVAL_PATH.exists() and not fresh:
        test_cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    done = {tc["input"] for tc in test_cases}

    todo = [g for g in goldens if g["question"] not in done]
    logger.info(f"{len(goldens)} goldens, {len(goldens) - len(todo)} already answered, {len(todo)} to go")

    failed = 0
    for count, golden in enumerate(todo, 1):
        try:
            result = answer(golden["question"], tags=["eval-dataset"])
        except Exception as e:
            failed += 1
            logger.error(f"[{count}/{len(todo)}] skipped: {type(e).__name__}: {e}")
            continue
        test_cases.append({
            "input": golden["question"],
            "actual_output": result["response"],
            "expected_output": golden["expected_answer"],
            "retrieval_context": [doc.page_content for doc in result["retrieved_docs"]],
            "context": golden.get("context", []),
            "source_files": golden.get("source_files", ""),
            "prompt_version": result.get("prompt_version"),
        })
        # fresh run: start the file over on the first answer, then keep appending
        EVAL_PATH.write_text(json.dumps(test_cases, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(f"[{count}/{len(todo)}] added test case")

    if fresh and not test_cases:
        EVAL_PATH.write_text("[]", encoding="utf-8")
    logger.info(f"Evaluation dataset: {len(test_cases)} test cases ({failed} failed) -> {EVAL_PATH}")
    flush()  # send the last traces to Langfuse before exiting
    return EVAL_PATH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N goldens")
    ap.add_argument("--fresh", action="store_true", help="ignore the existing dataset and redo all")
    args = ap.parse_args()
    generate_evaluation_dataset(fresh=args.fresh, limit=args.limit)


if __name__ == "__main__":
    main()
