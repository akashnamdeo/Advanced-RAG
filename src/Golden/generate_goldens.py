"""
Generate a synthetic golden Q&A dataset with DeepEval's Synthesizer,
using the pre-computed chunks + embeddings in
data/precomputed/chars1200_ov200_3small_d1536/embeddings/*.jsonl.

No vector DB needed: neighbours are found with numpy cosine similarity on the
same pre-computed vectors that are loaded into Chroma (Embedding/).

All defaults come from params.yaml -> golden_dataset (models, number of contexts,
neighbours, quality threshold, evolutions, output file ...); any CLI flag overrides
the params.yaml value for that run.

Usage (from the Advanced-RAG project root):
    uv add deepeval numpy                                  # once
    uv run python src/Golden/generate_goldens.py --dry-run # build + inspect contexts, no API calls
    uv run python src/Golden/generate_goldens.py           # everything from params.yaml
    uv run python src/Golden/generate_goldens.py --contexts 20 --per-context 1 --quality 0.7

Output (in src/Golden/output/):
    contexts_preview.json  the contexts sent to DeepEval (always written)
    goldens.json           full dataset (question, answer, context, source)
    goldens_review.csv     all goldens with their quality score, for manual review
    failed_contexts.json   contexts that errored (e.g. the model looped) and were skipped

Safe to re-run: goldens are saved after every context, and contexts already in
goldens.json are skipped, so a crash or Ctrl+C never costs you the finished ones.
Use --fresh to ignore the existing goldens.json and start over.
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

# src/Golden/generate_goldens.py -> project root is three levels up
ROOT = Path(__file__).resolve().parent.parent.parent
EMB_DIR = ROOT / "data" / "precomputed" / "chars1200_ov200_3small_d1536" / "embeddings"
META_FILE = ROOT / "data" / "raw" / "metadata.jsonl"
from config.parameter_config import golden_dataset_path, params_config  # noqa: E402

GOLDEN_PARAMS = params_config.golden_dataset
GOLDENS_JSON = golden_dataset_path()                 # <output_dir>/<golden_dataset_filename>.json
OUT_DIR = GOLDENS_JSON.parent

load_dotenv(ROOT / ".env")  # needs OPENAI_API_KEY (and optionally CHAT_MODEL)

from deepeval.models import OpenAIModel  # noqa: E402  (import after env is loaded)
from deepeval.synthesizer import Synthesizer  # noqa: E402
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig  # noqa: E402
from deepeval.synthesizer.types import Evolution  # noqa: E402

class PlainJSONOpenAIModel(OpenAIModel):
    """gpt-4o-mini without OpenAI's strict JSON-schema / JSON mode.

    In strict structured-output mode gpt-4o-mini sometimes never closes the JSON
    and pads the reply with whitespace/repeats until max_tokens
    (LengthFinishReasonError). Reporting both features as unsupported makes
    DeepEval use a normal chat completion and parse the JSON itself, which
    ends naturally after ~50 tokens.
    """

    def supports_structured_outputs(self):
        return False

    def supports_json_mode(self):
        return False


# Evolutions + weights from params.yaml (golden_dataset.evolution_config.evolutions),
# e.g. {"reasoning": 0.25, ...} -> {Evolution.REASONING: 0.25, ...}.
# Keep HYPOTHETICAL / IN_BREADTH out: they ask things the docs don't answer.
SAFE_EVOLUTIONS = {
    Evolution[name.upper()]: weight
    for name, weight in GOLDEN_PARAMS.evolution_config.evolutions.items()
}


def load_titles():
    titles = {}
    if META_FILE.exists():
        for line in META_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                titles[r["file"]] = r.get("title", r["file"])
    return titles


def looks_useless(text: str) -> bool:
    """Skip tiny chunks and reference-list chunks; they make bad questions."""
    if len(text) < 400:
        return True
    # figure / equation garbage: too few normal letters or words
    ascii_letters = sum(c.isascii() and c.isalpha() for c in text)
    if ascii_letters / len(text) < 0.65 or len(text.split()) < 60:
        return True
    # equations / symbols / non-English script: these can make the model loop
    non_ascii = sum(not c.isascii() for c in text)
    if non_ascii / len(text) > 0.02:
        return True
    # flowcharts / code dumps: few distinct words or lots of "name(" calls
    words = text.split()
    if len(set(words)) / len(words) < 0.5 or len(re.findall(r"\w\(", text)) > 10:
        return True
    lowered = text.lower()
    if lowered.lstrip().startswith("references"):
        return True
    citations = len(re.findall(r"\bet al\.|arxiv:|doi\.org|proceedings of", lowered))
    return citations >= 4


def load_chunks():
    if not EMB_DIR.exists():
        raise FileNotFoundError(f"No embeddings folder at {EMB_DIR}")
    ids, texts, sources, pages, vectors = [], [], [], [], []
    for path in sorted(EMB_DIR.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                ids.append(r["id"])
                texts.append(r["text"])
                sources.append(r["payload"].get("source", path.stem))
                pages.append(r["payload"].get("page"))
                vectors.append(r["vector"])
    vecs = np.asarray(vectors, dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return ids, texts, sources, pages, vecs


def build_contexts(texts, sources, vecs, n_contexts, neighbours, cross_ratio, seed):
    """
    Each context = 1 random seed chunk + its `neighbours` nearest chunks.
    With cross_ratio=0 every context stays inside the seed's own paper;
    a cross_ratio share pulls neighbours from OTHER papers (multi-hop questions).
    Seeds cycle through shuffled papers so one paper doesn't dominate, and a
    rejected/duplicate context is replaced, so you get exactly n_contexts
    (unless the corpus genuinely can't supply them).
    Returns contexts (chunk texts) and, per context, the chunk indices used.
    """
    rng = random.Random(seed)
    useless = np.array([looks_useless(t) for t in texts])
    by_source = {}
    for i, s in enumerate(sources):
        if not useless[i]:
            by_source.setdefault(s, []).append(i)

    papers = list(by_source)
    rng.shuffle(papers)
    src_arr = np.asarray(sources)

    contexts, picks_per_ctx, kinds = [], [], []
    used = set()
    attempts, max_attempts = 0, max(n_contexts * 20, 100)
    while len(contexts) < n_contexts and attempts < max_attempts and papers:
        paper = papers[attempts % len(papers)]
        attempts += 1
        seed_idx = rng.choice(by_source[paper])

        cross = cross_ratio > 0 and rng.random() < cross_ratio
        sims = vecs @ vecs[seed_idx]
        same = src_arr == src_arr[seed_idx]
        allowed = (~same if cross else same) & ~useless
        allowed[seed_idx] = False
        sims = np.where(allowed, sims, -1.0)
        order = [int(j) for j in np.argsort(-sims) if sims[j] > 0][:neighbours]

        picks = [seed_idx] + order
        key = tuple(sorted(picks))
        if len(picks) < neighbours + 1 or key in used:
            continue  # not enough good neighbours, or duplicate: try another seed
        used.add(key)
        contexts.append([texts[j] for j in picks])
        picks_per_ctx.append(picks)
        kinds.append("multi_doc" if cross else "single_doc")

    if len(contexts) < n_contexts:
        print(f"  WARNING: only built {len(contexts)}/{n_contexts} contexts")
    return contexts, picks_per_ctx, kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", type=int, default=GOLDEN_PARAMS.context_construction_config.num_contexts, help="how many contexts to build")
    ap.add_argument("--per-context", type=int, default=GOLDEN_PARAMS.max_goldens_per_context, help="max goldens per context")
    ap.add_argument("--neighbours", type=int, default=GOLDEN_PARAMS.context_construction_config.neighbours, help="extra chunks added to each seed chunk")
    ap.add_argument("--cross-ratio", type=float, default=GOLDEN_PARAMS.context_construction_config.cross_ratio,
                    help="share of multi-paper contexts (0 = every question from one PDF)")
    ap.add_argument("--model", default=GOLDEN_PARAMS.dataset_model, help="generator model")
    ap.add_argument("--critic-model", default=GOLDEN_PARAMS.filtration_config.filtration_critic_model, help="model that scores question quality")
    ap.add_argument("--quality", type=float, default=GOLDEN_PARAMS.filtration_config.filtration_threshold, help="min question quality (0-1); DeepEval default is 0.5")
    ap.add_argument("--retries", type=int, default=GOLDEN_PARAMS.filtration_config.max_quality_retries, help="regenerate a question this many times if below --quality")
    ap.add_argument("--evolutions", type=int, default=GOLDEN_PARAMS.evolution_config.num_evolutions, help="how many times each question is rewritten harder")
    ap.add_argument("--seed", type=int, default=GOLDEN_PARAMS.context_construction_config.seed)
    ap.add_argument("--max-tokens", type=int, default=GOLDEN_PARAMS.max_tokens,
                    help="cap on each LLM reply; a looping call stops here instead of at 16k tokens")
    ap.add_argument("--temperature", type=float, default=GOLDEN_PARAMS.temperature,
                    help="a little randomness makes repetition loops less likely than 0")
    ap.add_argument("--fresh", action="store_true", help="ignore the existing golden dataset and start over")
    ap.add_argument("--dry-run", action="store_true", help="build contexts only; no LLM calls")
    args = ap.parse_args()

    model = args.model
    critic_model = args.critic_model

    titles = load_titles()
    print("Loading chunks + embeddings ...")
    ids, texts, sources, pages, vecs = load_chunks()
    print(f"  {len(texts)} chunks from {len(set(sources))} papers")

    contexts, picks_per_ctx, kinds = build_contexts(
        texts, sources, vecs, args.contexts, args.neighbours, args.cross_ratio, args.seed
    )
    print(f"  built {len(contexts)} contexts "
          f"({kinds.count('single_doc')} single-paper, {kinds.count('multi_doc')} multi-paper)")

    # per-context traceability: which chunks (ids/pages) each context came from
    ctx_info = []
    for picks, kind in zip(picks_per_ctx, kinds):
        srcs = sorted({sources[j] for j in picks})
        ctx_info.append({
            "type": kind,
            "source_files": " + ".join(srcs),
            "chunk_ids": [ids[j] for j in picks],
            "pages": [pages[j] for j in picks],
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    preview_path = OUT_DIR / "contexts_preview.json"
    preview_path.write_text(json.dumps(
        [{**info, "context": ctx} for info, ctx in zip(ctx_info, contexts)],
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  contexts written to {preview_path}")

    if args.dry_run:
        print("Dry run: no goldens generated.")
        return

    json_path = GOLDENS_JSON
    csv_path = OUT_DIR / "goldens_review.csv"
    failed_path = OUT_DIR / "failed_contexts.json"

    # resume: keep goldens already generated for these exact contexts
    rows = []
    if json_path.exists() and not args.fresh:
        rows = json.loads(json_path.read_text(encoding="utf-8"))
    done_keys = {tuple(r.get("chunk_ids") or []) for r in rows}
    todo = [(c, info) for c, info in zip(contexts, ctx_info)
            if tuple(info["chunk_ids"]) not in done_keys]
    if len(todo) < len(contexts):
        print(f"  resuming: {len(contexts) - len(todo)} contexts already done, {len(todo)} to go")
    if not todo:
        print("Nothing to do: all contexts already have goldens (use --fresh to redo).")

    def make_model(name):
        return PlainJSONOpenAIModel(model=name, temperature=args.temperature,
                           generation_kwargs={"max_tokens": args.max_tokens})

    synth = Synthesizer(
        model=make_model(model),
        filtration_config=FiltrationConfig(
            synthetic_input_quality_threshold=args.quality,
            max_quality_retries=args.retries,
            critic_model=make_model(critic_model),
        ),
        evolution_config=EvolutionConfig(
            num_evolutions=args.evolutions,
            evolutions=SAFE_EVOLUTIONS,
        ),
    )

    def save():
        json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig opens cleanly in Excel
            w = csv.writer(f)
            w.writerow(["keep", "quality", "type", "question", "expected_answer",
                        "source_files", "titles", "pages", "context"])
            for r in rows:
                w.writerow(["", r["quality"], r["type"], r["question"], r["expected_answer"],
                            r["source_files"], r["titles"], r["pages"], " ||| ".join(r["context"])])

    failed = []
    if todo:
        print(f"Generating goldens with {model} (critic: {critic_model}, "
              f"max {args.max_tokens} tokens/reply) - one context at a time ...")
    for n, (ctx, info) in enumerate(todo, 1):
        print(f"\n[{n}/{len(todo)}] {info['source_files']} pages {info['pages']}")
        try:
            goldens = synth.generate_goldens_from_contexts(
                contexts=[ctx],
                source_files=[info["source_files"]],
                include_expected_output=True,
                max_goldens_per_context=args.per_context,
            )
        except BaseException as e:  # e.g. LengthFinishReasonError, or a cancelled async task
            if isinstance(e, KeyboardInterrupt):
                raise
            print(f"  SKIPPED: {type(e).__name__}: {str(e)[:200]}")
            failed.append({**info, "error": f"{type(e).__name__}: {str(e)[:500]}", "context": ctx})
            continue

        for g in goldens:
            src = g.source_file or info["source_files"]
            meta = getattr(g, "additional_metadata", None) or {}
            score = meta.get("synthetic_input_quality")
            rows.append({
                "question": g.input,
                "expected_answer": g.expected_output,
                "quality": round(float(score), 3) if score is not None else None,
                "evolutions": meta.get("evolutions"),
                "type": info["type"],
                "source_files": src,
                "titles": " + ".join(titles.get(s, s) for s in src.split(" + ") if s),
                "pages": info["pages"],
                "chunk_ids": info["chunk_ids"],
                "context": list(g.context or ctx),
            })
        save()  # after every context, so nothing finished is ever lost

    if rows:
        save()
    if failed:
        failed_path.write_text(json.dumps(failed, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n{len(failed)} context(s) failed and were skipped -> {failed_path}")
        print("  Re-run the same command to retry only those, or use a different --seed.")

    print(f"\nDone: {len(rows)} goldens")
    print(f"  {json_path}")
    print(f"  {csv_path}  <- review this, mark keep=Y/N")


if __name__ == "__main__":
    main()
