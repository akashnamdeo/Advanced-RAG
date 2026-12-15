"""One-off: split the old shared Embedding/chroma.sqlite3 into one folder per collection.

Old layout:  Embedding/chroma.sqlite3 (+ uuid folders)   all collections together
New layout:  Embedding/<collection_name>/chroma.sqlite3  one store per build config

Copies the stored vectors as they are (no embedding calls). Collections that already
have their own folder are skipped. The old shared files are left untouched; delete
Embedding/chroma.sqlite3 and the uuid folders next to it once --list looks right.

    uv run python utils/split_local_vector_store.py
"""
from pathlib import Path

import chromadb

VECTOR_STORE_ROOT = Path(__file__).resolve().parent.parent / "Embedding"
LEGACY_NAME = "advanced_rag"
PRECOMPUTED_NAME = "advanced_rag_cs1200_ov200_3small_d1536"
BATCH = 1000


def main() -> None:
    if not (VECTOR_STORE_ROOT / "chroma.sqlite3").exists():
        print(f"No shared store at {VECTOR_STORE_ROOT / 'chroma.sqlite3'} - nothing to split")
        return
    old = chromadb.PersistentClient(path=VECTOR_STORE_ROOT.as_posix())
    for src in old.list_collections():
        name = PRECOMPUTED_NAME if src.name == LEGACY_NAME else src.name
        target = VECTOR_STORE_ROOT / name
        if (target / "chroma.sqlite3").exists():
            print(f"skip {name}: already has its own folder")
            continue
        meta = dict(src.metadata or {})
        if src.name == LEGACY_NAME:
            meta.update({"chunk_unit": "chars", "chunk_size": 1200, "chunk_overlap": 200,
                         "embedding_model": "text-embedding-3-small", "embedding_dimensions": 1536,
                         "source": "precomputed", "complete": True})
        dst = chromadb.PersistentClient(path=target.as_posix()).get_or_create_collection(name=name, metadata=meta)
        total = src.count()
        for offset in range(0, total, BATCH):
            batch = src.get(limit=BATCH, offset=offset, include=["embeddings", "documents", "metadatas"])
            dst.upsert(ids=batch["ids"], embeddings=batch["embeddings"],
                       documents=batch["documents"], metadatas=batch["metadatas"])
        print(f"{name}: {dst.count()}/{total} chunks -> {target}  complete={meta.get('complete')}")


if __name__ == "__main__":
    main()
