"""Get the vector store for the current params.yaml from S3, or build it and save it to S3.

    uv run python src/experiment/prepare_vector_store.py              # restore or build, then upload
    uv run python src/experiment/prepare_vector_store.py --no-upload  # never write to S3

S3 layout (bucket = DATA_BUCKET in .env locally, repository variable in CI):
    raw/pdfs/<paper>.pdf
    raw/metadata.jsonl
    precomputed/<PRECOMPUTED_NAME>/{manifest.json, embeddings/<paper>.jsonl}
    vectorstores/<collection_name>/{manifest.json, chroma/...}

Steps:
  1. vectorstores/<collection>/ is in S3 and not on disk -> download it (no embedding cost)
  2. still not complete -> download the inputs it needs:
        config == precomputed -> precomputed embeddings (free to load)
        anything else         -> raw PDFs (chunk + embed, costs embedding tokens)
     and build it with ensure_vector_store()
  3. not in S3 yet -> upload chroma/ and then manifest.json. manifest.json is written
     last, so a half-uploaded store is never picked up by the next run.
Files already on disk with the same size are not downloaded again.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from app.clients import logger
from app.vector_store_config import (ACTIVE_CONFIG, COLLECTION_NAME, EMBEDDINGS_SOURCE_DIR, METADATA_PATH,
                                     PDF_DIR, PRECOMPUTED, PRECOMPUTED_NAME, VECTOR_STORE_DIR)

RAW_PDFS_PREFIX = "raw/pdfs/"
RAW_METADATA_KEY = "raw/metadata.jsonl"
PRECOMPUTED_PREFIX = f"precomputed/{PRECOMPUTED_NAME}/embeddings/"
STORE_PREFIX = f"vectorstores/{COLLECTION_NAME}/"
STORE_FILES_PREFIX = STORE_PREFIX + "chroma/"
MANIFEST_KEY = STORE_PREFIX + "manifest.json"


def get_bucket() -> str:
    bucket = os.getenv("DATA_BUCKET")
    if not bucket:
        sys.exit("DATA_BUCKET is not set (.env locally, repository variable in CI)")
    return bucket


def key_exists(s3, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def download_file(s3, bucket: str, key: str, size: int, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size == size:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(bucket, key, str(dest))
    return True


def download_prefix(s3, bucket: str, prefix: str, local_dir: Path) -> int:
    """Download every object under prefix into local_dir; returns how many were fetched."""
    fetched = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(prefix):]
            if rel and not rel.endswith("/"):
                fetched += download_file(s3, bucket, obj["Key"], obj["Size"], local_dir / rel)
    logger.info(f"s3://{bucket}/{prefix} -> {local_dir}: {fetched} file(s) downloaded")
    return fetched


def upload_dir(s3, bucket: str, local_dir: Path, prefix: str) -> int:
    files = [p for p in sorted(local_dir.rglob("*")) if p.is_file()]
    for path in files:
        s3.upload_file(str(path), bucket, prefix + path.relative_to(local_dir).as_posix())
    logger.info(f"{local_dir} -> s3://{bucket}/{prefix}: {len(files)} file(s) uploaded")
    return len(files)


def download_build_inputs(s3, bucket: str) -> None:
    obj = s3.head_object(Bucket=bucket, Key=RAW_METADATA_KEY)
    download_file(s3, bucket, RAW_METADATA_KEY, obj["ContentLength"], METADATA_PATH)
    if ACTIVE_CONFIG == PRECOMPUTED:
        download_prefix(s3, bucket, PRECOMPUTED_PREFIX, EMBEDDINGS_SOURCE_DIR)
    else:
        download_prefix(s3, bucket, RAW_PDFS_PREFIX, PDF_DIR)


def write_step_summary(result: dict) -> None:
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("### Vector store\n```json\n" + json.dumps(result, indent=2) + "\n```\n")


def prepare(upload: bool = True) -> dict:
    """Restore / build the store for the current params.yaml; upload it if new and upload=True."""
    s3 = boto3.client("s3", region_name=os.getenv("AWS_REGION"))
    bucket = get_bucket()
    logger.info(f"Vector store {COLLECTION_NAME} | config {ACTIVE_CONFIG}")

    # 1. restore from S3 (only when there is no local copy to protect)
    in_s3 = key_exists(s3, bucket, MANIFEST_KEY)
    restored = False
    if in_s3 and not (VECTOR_STORE_DIR / "chroma.sqlite3").exists():
        download_prefix(s3, bucket, STORE_FILES_PREFIX, VECTOR_STORE_DIR)
        restored = True

    # 2. build if still incomplete (Chroma is opened only after the download above)
    from app import vector_store as vs
    meta = vs.collection.metadata or {}
    if not (meta.get("complete") and vs.collection.count() > 0):
        download_build_inputs(s3, bucket)
    stats = vs.ensure_vector_store()

    # 3. save to S3 if it isn't there yet
    uploaded = False
    if not in_s3 and upload:
        upload_dir(s3, bucket, VECTOR_STORE_DIR, STORE_FILES_PREFIX)
        manifest = {"collection": COLLECTION_NAME, "config": ACTIVE_CONFIG,
                    "source": stats.get("source", "local"), "chunks": stats["total_chunks"],
                    "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "git_sha": os.getenv("GITHUB_SHA", "local")}
        s3.put_object(Bucket=bucket, Key=MANIFEST_KEY, Body=json.dumps(manifest, indent=2).encode(),
                      ContentType="application/json")
        uploaded = True

    action = "restored_from_s3" if restored else stats["action"]
    result = {"collection": COLLECTION_NAME, "action": action, "chunks": stats["total_chunks"],
              "uploaded_to_s3": uploaded, "s3_path": f"s3://{bucket}/{STORE_PREFIX}"}
    logger.info(f"Vector store ready: {result}")
    write_step_summary(result)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-upload", action="store_true", help="do not upload a newly built store to S3")
    args = ap.parse_args()
    prepare(upload=not args.no_upload)


if __name__ == "__main__":
    main()
