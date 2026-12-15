"""Build config, collection name and data paths of the vector store.

No Chroma import here, so the S3 sync can decide what to download before any
store is opened.

Local layout (mirrors the S3 bucket):
    data/raw/pdfs/<paper>.pdf
    data/raw/metadata.jsonl
    data/precomputed/<PRECOMPUTED_NAME>/embeddings/<paper>.jsonl
    Embedding/<collection_name>/          one Chroma DB per build config
"""
from app.clients import app_params, PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PDF_DIR = RAW_DIR / "pdfs"                                   # source documents
METADATA_PATH = RAW_DIR / "metadata.jsonl"                   # arXiv title + url per PDF
PRECOMPUTED_NAME = "chars1200_ov200_3small_d1536"
PRECOMPUTED_DIR = DATA_DIR / "precomputed" / PRECOMPUTED_NAME
EMBEDDINGS_SOURCE_DIR = PRECOMPUTED_DIR / "embeddings"       # ready-made chunk vectors
VECTOR_STORE_ROOT = PROJECT_ROOT / "Embedding"               # one sub-folder per build config

BUILD_KEYS = ("chunk_unit", "chunk_size", "chunk_overlap", "embedding_model", "embedding_dimensions")
# how the pre-computed vectors were produced (1200-char chunks, 200 overlap, per page)
PRECOMPUTED = {"chunk_unit": "chars", "chunk_size": 1200, "chunk_overlap": 200,
               "embedding_model": "text-embedding-3-small", "embedding_dimensions": 1536}


def build_config() -> dict:
    cfg = {k: getattr(app_params, k) for k in BUILD_KEYS}
    if cfg["chunk_unit"] == "tokens":  # the tokenizer only matters when sizing by tokens
        cfg["tokenizer_encoding"] = app_params.tokenizer_encoding
    return cfg


def collection_name_for(cfg: dict) -> str:
    model = cfg["embedding_model"].replace("text-embedding-", "").replace("-", "")
    unit = "t" if cfg.get("chunk_unit") == "tokens" else ""
    name = (f"{app_params.collection_name}_cs{cfg['chunk_size']}{unit}_ov{cfg['chunk_overlap']}"
            f"_{model}_d{cfg['embedding_dimensions']}")
    if cfg.get("tokenizer_encoding"):
        name += "_" + cfg["tokenizer_encoding"].replace("_", "")
    return name


ACTIVE_CONFIG = build_config()
COLLECTION_NAME = collection_name_for(ACTIVE_CONFIG)
VECTOR_STORE_DIR = VECTOR_STORE_ROOT / COLLECTION_NAME
