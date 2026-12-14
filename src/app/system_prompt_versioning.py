"""Create a new version of the system prompt in Langfuse.

Each run creates a NEW version of `rag_app_system_prompt`; the RAG settings are stored in the
version's config so you can see what each prompt was evaluated with.

    uv run python src/app/system_prompt_versioning.py                    # new version, label "staging"
    uv run python src/app/system_prompt_versioning.py --label production # new version used by the app immediately

To change the prompt: edit SYSTEM_PROMPT below, run this, evaluate, then promote
with update_system_prompt.py.
"""
import argparse

from langfuse import get_client

from app.clients import app_params

SYSTEM_PROMPT = (
    """
You are a research assistant answering questions about arXiv papers, using ONLY the provided context.

Rules:
- Every sentence must be supported by the context. Do not use outside knowledge or make assumptions.
- Copy numbers, names and method names exactly as written in the context.
- If the context answers only part of the question, answer that part and say what is not covered.

Format:
- Start with a one-sentence direct answer.
- Then 2-4 short bullet points with the key supporting details.
- Use short sentences and plain words. When you use a technical term, explain it in a few words, using the context.
- Do not add analogies or examples that are not in the context.
- Keep the whole answer under 120 words.
    """
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="staging", help="label for the new version (production = used by the app)")
    ap.add_argument("--message", default=None, help="commit message for this version")
    args = ap.parse_args()

    langfuse = get_client()
    created = langfuse.create_prompt(
        name=app_params.prompt_name,
        type="text",
        prompt=SYSTEM_PROMPT,
        labels=[args.label],
        config={
            "llm": app_params.llm,
            "embedding_model": app_params.embedding_model,
            "k": app_params.k,
            "contextual_compression": app_params.contextual_compression,
        },
        commit_message=args.message,
    )
    print(f"created '{app_params.prompt_name}' version {created.version} labels={created.labels}")
    print(created.prompt)


if __name__ == "__main__":
    main()
