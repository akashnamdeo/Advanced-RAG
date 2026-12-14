"""Build (or reuse) the vector store for the current params.yaml.

Each build config has its own collection: the collection for the current chunk_size / chunk_overlap / embedding model is built
only if it doesn't exist yet. The experiment pipeline runs this step first.

    uv run python src/experiment/rebuild_vector_store.py           # build if missing, else reuse
    uv run python src/experiment/rebuild_vector_store.py --force   # delete + rebuild current config
    uv run python src/experiment/rebuild_vector_store.py --list    # show all built collections
"""
import argparse

from app.vector_store import client, ensure_vector_store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="delete and rebuild the current config's collection")
    ap.add_argument("--list", action="store_true", help="list the collections in Embedding/")
    args = ap.parse_args()

    if args.list:
        for c in client.list_collections():
            print(f"{c.name:<50} {c.count():>7} chunks  {c.metadata}")
        return
    print(ensure_vector_store(force=args.force))


if __name__ == "__main__":
    main()
