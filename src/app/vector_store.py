"""Chroma vector store: build, persist and query the document collections.

One collection PER BUILD CONFIG, all inside Embedding/:
    <collection_name>_cs<chunk_size>[t]_ov<chunk_overlap>_<model>_d<dims>[_<encoding>]
    e.g. advanced_rag_cs1200_ov200_3small_d1536          (chunk_unit: chars)
         advanced_rag_cs270t_ov30_3small_d1536_o200kbase  (chunk_unit: tokens)

The build config = chunk_unit, chunk_size, chunk_overlap, embedding_model,
embedding_dimensions (+ tokenizer_encoding when chunk_unit is tokens) in params.yaml. Change any of them and the app points at a different collection;
ensure_vector_store() then builds it (the experiment pipeline calls it first).
Switching back to an earlier config reuses its collection - no re-embedding.

Two ways a collection gets built:
  * config == PRECOMPUTED (1200 / 200 chars, text-embedding-3-small, 1536):
        load the vectors already in data/embeddings/*.jsonl  (free, no API calls)
  * anything else:
        read data/pdfs -> chunk each page -> embed with OpenAI -> upsert   (costs embedding tokens)
Both are idempotent: chunk ids are "<pdf>::<index>" with a content hash, so an
interrupted build resumes and only embeds what is missing or changed.
"""
import hashlib
import json
import logging
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_chroma import Chroma
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import DocumentCompressorPipeline, LLMChainExtractor
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.clients import app_params, logger, PROJECT_ROOT

PDF_DIR = PROJECT_ROOT / "data" / "pdfs"                        # source documents
EMBEDDINGS_SOURCE_DIR = PROJECT_ROOT / "data" / "embeddings"   # pre-computed vectors
METADATA_PATH = PROJECT_ROOT / "data" / "metadata.jsonl"        # arXiv title + url per PDF
VECTOR_STORE_DIR = PROJECT_ROOT / "Embedding"                   # persisted Chroma DB

UPSERT_BATCH_SIZE = 1000   # under Chroma's max batch size
EMBED_BATCH_SIZE = 256     # chunks per OpenAI embeddings request
LEGACY_COLLECTION = app_params.collection_name  # name used before per-config collections

BUILD_KEYS = ("chunk_unit", "chunk_size", "chunk_overlap", "embedding_model", "embedding_dimensions")
# how data/chunks + data/embeddings were produced (1200-char chunks, 200 overlap, per page)
PRECOMPUTED = {"chunk_unit": "chars", "chunk_size": 1200, "chunk_overlap": 200,
               "embedding_model": "text-embedding-3-small", "embedding_dimensions": 1536}

logging.getLogger("pypdf").setLevel(logging.ERROR)  # pypdf warns loudly on odd PDFs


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

logger.info(f"Vector store collection: {COLLECTION_NAME}")

# Opens (or creates) the persisted store; nothing is read, chunked or embedded
# until ensure_vector_store() is called explicitly.
client = chromadb.PersistentClient(path=VECTOR_STORE_DIR.as_posix())


def _migrate_legacy_collection() -> None:
    """Rename the old single 'advanced_rag' collection (pre-computed vectors) to its per-config name."""
    names = {c.name for c in client.list_collections()}
    precomputed_name = collection_name_for(PRECOMPUTED)
    if LEGACY_COLLECTION in names and precomputed_name not in names and LEGACY_COLLECTION != precomputed_name:
        legacy = client.get_collection(LEGACY_COLLECTION)
        legacy.modify(name=precomputed_name,
                      metadata={**PRECOMPUTED, "source": "precomputed", "complete": True})
        logger.info(f"Renamed legacy collection '{LEGACY_COLLECTION}' -> '{precomputed_name}'")


_migrate_legacy_collection()
collection = client.get_or_create_collection(name=COLLECTION_NAME, metadata={**ACTIVE_CONFIG, "complete": False})


@lru_cache(maxsize=1)
def get_embedder() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=app_params.embedding_model,
                            dimensions=app_params.embedding_dimensions,
                            chunk_size=EMBED_BATCH_SIZE)


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    # LangChain wrapper over the active collection; the embedder embeds the QUERY at search time
    return Chroma(client=client, collection_name=COLLECTION_NAME, embedding_function=get_embedder())


# The stock LLMChainExtractor calls the compression LLM once per chunk, one after
# another. batch() fans the calls out across a thread pool.
class ParallelLLMChainExtractor(LLMChainExtractor):

    def compress_documents(self, documents: Sequence[Document], query: str,
                           callbacks: Callbacks | None = None) -> Sequence[Document]:
        inputs = [self.get_input(query, doc) for doc in documents]
        outputs = self.llm_chain.batch(inputs, config={"callbacks": callbacks})
        return [Document(page_content=output, metadata=doc.metadata)
                for doc, output in zip(documents, outputs) if output]


class LLMReranker(BaseDocumentCompressor):
    """Ranks retrieved chunks by relevance with ONE LLM call and keeps the top_n.

    Vector search retrieves wide (fetch_k, good for recall); this puts the truly
    relevant chunks first and cuts to k (good for precision). Plain-JSON reply,
    parsed defensively: a bad reply falls back to the vector-search order.
    """
    llm: Any
    top_n: int = 6

    def compress_documents(self, documents: Sequence[Document], query: str,
                           callbacks: Callbacks | None = None) -> Sequence[Document]:
        documents = list(documents)
        if len(documents) <= self.top_n:
            return documents
        numbered = "\n\n".join(f"[{i}] {d.page_content[:1500]}" for i, d in enumerate(documents))
        prompt = (f"Question: {query}\n\nPassages:\n{numbered}\n\n"
                  f"Return ONLY a JSON list of the {self.top_n} passage numbers most useful for "
                  f"answering the question, most relevant first. Example: [3, 0, 7]")
        try:
            reply = self.llm.invoke(prompt, config={"callbacks": callbacks, "run_name": "rerank"}).content
            order = [i for i in json.loads(reply[reply.index("["): reply.rindex("]") + 1])
                     if isinstance(i, int) and 0 <= i < len(documents)]
        except Exception as e:  # bad JSON / API hiccup -> keep vector order
            logger.warning(f"Reranker fallback to vector order: {type(e).__name__}: {e}")
            order = []
        keep = list(dict.fromkeys(order))[: self.top_n]
        keep += [i for i in range(len(documents)) if i not in keep][: self.top_n - len(keep)]
        return [documents[i] for i in keep]


def get_retriever():
    # retrieve wide when reranking, then rerank -> k; compression (if on) runs on the kept chunks only
    fetch = app_params.fetch_k if app_params.rerank else app_params.k
    retriever = get_vector_store().as_retriever(search_type=app_params.search_type,
                                                search_kwargs={"k": fetch})
    steps = []
    if app_params.rerank:
        steps.append(LLMReranker(llm=ChatOpenAI(model=app_params.rerank_llm, temperature=0),
                                 top_n=app_params.k))
    if app_params.contextual_compression:
        steps.append(ParallelLLMChainExtractor.from_llm(ChatOpenAI(model=app_params.compression_llm)))
    if not steps:
        return retriever
    compressor = steps[0] if len(steps) == 1 else DocumentCompressorPipeline(transformers=steps)
    return ContextualCompressionRetriever(base_compressor=compressor, base_retriever=retriever)


# ---------------------------------------------------------------- helpers
def chunk_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def load_pdf_metadata(metadata_path: Path = METADATA_PATH) -> dict[str, dict]:
    """file name -> {title, url} from data/metadata.jsonl."""
    if not metadata_path.exists():
        return {}
    meta = {}
    for line in metadata_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            meta[rec["file"]] = {"title": rec.get("title", ""), "url": rec.get("url", "")}
    return meta


def _existing_hashes(ids: list[str]) -> dict[str, str]:
    existing = collection.get(ids=ids, include=["metadatas"])
    return {i: (m or {}).get("chunk_hash") for i, m in zip(existing["ids"], existing["metadatas"])}


def _upsert(ids, embeddings, documents, metadatas) -> None:
    for start in range(0, len(ids), UPSERT_BATCH_SIZE):
        end = start + UPSERT_BATCH_SIZE
        collection.upsert(ids=ids[start:end], embeddings=embeddings[start:end],
                          documents=documents[start:end], metadatas=metadatas[start:end])


# ---------------------------------------------------------------- build: pre-computed vectors
def load_precomputed() -> dict:
    """Load data/embeddings/*.jsonl (already chunked + embedded) into the collection. No API calls."""
    pdf_meta = load_pdf_metadata()
    files = sorted(EMBEDDINGS_SOURCE_DIR.glob("*.jsonl"))
    skipped, ids, embeddings, documents, metadatas = [], [], [], [], []

    for file_path in files:
        try:
            records = [json.loads(l) for l in file_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"Could not read {file_path.name}: {e}")
            skipped.append(file_path.name)
            continue
        if not records:
            skipped.append(file_path.name)
            continue

        source = records[0]["payload"]["source"]
        candidate_ids = [f"{source}::{i}" for i in range(len(records))]
        existing = _existing_hashes(candidate_ids)
        for chunk_id, rec in zip(candidate_ids, records):
            if len(rec["vector"]) != app_params.embedding_dimensions:
                raise ValueError(f"{file_path.name}: vector has {len(rec['vector'])} dims, "
                                 f"params.yaml expects {app_params.embedding_dimensions}")
            new_hash = chunk_hash(rec["text"])
            if existing.get(chunk_id) == new_hash:
                continue
            payload, info = rec.get("payload", {}), pdf_meta.get(source, {})
            ids.append(chunk_id)
            embeddings.append(rec["vector"])
            documents.append(rec["text"])
            metadatas.append({"source": source, "page": int(payload.get("page", 0)),
                              "title": info.get("title") or payload.get("title", ""),
                              "url": info.get("url") or payload.get("url", ""),
                              "chunk_uuid": rec.get("id", ""), "chunk_hash": new_hash})
    if ids:
        _upsert(ids, embeddings, documents, metadatas)
    return {"source": "precomputed", "files_scanned": len(files), "chunks_added": len(ids),
            "skipped_files": skipped, "embedding_tokens_est": 0}


upsert_documents = load_precomputed  # backwards-compatible name


# ---------------------------------------------------------------- build: from PDFs
def chunk_pdf(pdf_path: Path, splitter: RecursiveCharacterTextSplitter) -> list[tuple[int, str]]:
    """[(page_number, chunk_text), ...]; chunks never span pages, like the pre-computed ones."""
    from pypdf import PdfReader

    chunks = []
    reader = PdfReader(pdf_path)
    for page_no, page in enumerate(reader.pages, 1):
        try:
            text = " ".join((page.extract_text() or "").split())  # normalise whitespace
        except Exception as e:  # a broken page shouldn't kill the whole PDF
            logger.warning(f"{pdf_path.name} page {page_no}: {e}")
            continue
        for piece in splitter.split_text(text):
            if piece.strip():
                chunks.append((page_no, piece))
    return chunks


def build_from_pdfs() -> dict:
    """data/pdfs -> chunk (chunk_size / chunk_overlap in chars or tokens, per page) -> embed -> upsert.

    Embeds and saves PDF by PDF, so an interrupted build resumes where it stopped.
    """
    pdf_meta = load_pdf_metadata()
    if app_params.chunk_unit == "tokens":
        # size in tokens of the given tiktoken encoding (o200k_base = gpt-4o family)
        splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=app_params.tokenizer_encoding,
            chunk_size=app_params.chunk_size, chunk_overlap=app_params.chunk_overlap)
    else:
        splitter = RecursiveCharacterTextSplitter(chunk_size=app_params.chunk_size,
                                                  chunk_overlap=app_params.chunk_overlap)
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs in {PDF_DIR}")

    embedder = get_embedder()
    skipped, added, chars_embedded = [], 0, 0
    for n, pdf_path in enumerate(pdfs, 1):
        try:
            chunks = chunk_pdf(pdf_path, splitter)
        except Exception as e:
            logger.warning(f"[{n}/{len(pdfs)}] {pdf_path.name}: could not read ({e})")
            skipped.append(pdf_path.name)
            continue
        if not chunks:
            skipped.append(pdf_path.name)
            continue

        source = pdf_path.name
        candidate_ids = [f"{source}::{i}" for i in range(len(chunks))]
        existing = _existing_hashes(candidate_ids)
        todo = [(cid, page, text) for cid, (page, text) in zip(candidate_ids, chunks)
                if existing.get(cid) != chunk_hash(text)]
        if not todo:
            continue

        texts = [t for _, _, t in todo]
        vectors = embedder.embed_documents(texts)
        info = pdf_meta.get(source, {})
        _upsert(ids=[cid for cid, _, _ in todo], embeddings=vectors, documents=texts,
                metadatas=[{"source": source, "page": page, "title": info.get("title", ""),
                            "url": info.get("url", ""), "chunk_uuid": "", "chunk_hash": chunk_hash(text)}
                           for _, page, text in todo])
        added += len(todo)
        chars_embedded += sum(len(t) for t in texts)
        logger.info(f"[{n}/{len(pdfs)}] {source}: {len(chunks)} chunks, embedded {len(todo)}")

    return {"source": "pdfs", "files_scanned": len(pdfs), "chunks_added": added,
            "skipped_files": skipped, "embedding_tokens_est": chars_embedded // 4}


# ---------------------------------------------------------------- entry point
def ensure_vector_store(force: bool = False) -> dict:
    """Make sure the collection for the CURRENT params.yaml build config exists and is complete.

    Reuses it if already built; otherwise builds it (from pre-computed vectors or from the PDFs).
    force=True deletes and rebuilds the active collection.
    """
    global collection
    if force:
        client.delete_collection(COLLECTION_NAME)
        collection = client.get_or_create_collection(name=COLLECTION_NAME,
                                                     metadata={**ACTIVE_CONFIG, "complete": False})
        get_vector_store.cache_clear()
        logger.info(f"Deleted collection {COLLECTION_NAME} for a forced rebuild")

    meta = collection.metadata or {}
    if meta.get("complete") and collection.count() > 0:
        logger.info(f"Vector store up to date: {COLLECTION_NAME} ({collection.count()} chunks) - reused")
        return {"collection": COLLECTION_NAME, "action": "reused", "total_chunks": collection.count()}

    logger.info(f"Building vector store {COLLECTION_NAME} for config {ACTIVE_CONFIG} ...")
    stats = load_precomputed() if ACTIVE_CONFIG == PRECOMPUTED else build_from_pdfs()

    collection.modify(metadata={**ACTIVE_CONFIG, "source": stats["source"], "complete": True})
    stats.update({"collection": COLLECTION_NAME, "action": "built", "total_chunks": collection.count()})
    logger.info(f"Vector store built: {stats}")
    return stats
