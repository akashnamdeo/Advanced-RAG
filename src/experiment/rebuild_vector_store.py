"""Build (or reuse) the local vector store for the current params.yaml.

Each build config has its own folder Embedding/<collection_name>/: the store for the
current chunk_size / chunk_overlap / embedding model is built only if it doesn't exist yet.
No S3 here: prepare_vector_store.py restores from / saves to S3.

    uv run python src/experiment/rebuild_vector_store.py           # build if missing, else reuse
    uv run python src/experiment/rebuild_vector_store.py --force   # delete + rebuild current config
    uv run python src/experiment/rebuild_vector_store.py --list    # show all built stores
"""
import argparse

import chromadb

from app.vector_store_config import VECTOR_STORE_ROOT


def list_stores() -> None:
    folders = sorted(d for d in VECTOR_STORE_ROOT.iterdir() if (d / "chroma.sqlite3").exists()) \
        if VECTOR_STORE_ROOT.exists() else []
    for folder in folders:
        for c in chromadb.PersistentClient(path=folder.as_posix()).list_collections():
            print(f"{c.name:<50} {c.count():>7} chunks  {c.metadata}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="delete and rebuild the current config's collection")
    ap.add_argument("--list", action="store_true", help="list the stores in Embedding/")
    args = ap.parse_args()

    if args.list:
        list_stores()
        return
    from app.vector_store import ensure_vector_store
    print(ensure_vector_store(force=args.force))


if __name__ == "__main__":
    main()
