"""HTTP API for the RAG app (guarded LangGraph flow) and the chat UI.

    uv run uvicorn api.main:app --reload --port 8000      ->  http://localhost:8000

Endpoints
    POST /api/chat               message -> answer + sources + guardrail result
    GET  /api/health             liveness: the process is up (no external calls)
    GET  /api/health/retriever   vector store loaded and complete; ?deep=true also runs a real search
    GET  /api/health/generator   LLM answers a 1-token ping and the system prompt loads from Langfuse;
                                 cached 30 s, ?fresh=true checks now
    GET  /api/health/ready       retriever + generator together (503 if either is down)
    GET  /api/info               app title, models, collection, number of documents
    GET  /api/documents          documents in the knowledge base (title, url, pages, chunks)
    GET  /                       chat UI (frontend/), when that folder exists

Environment
    APP_TITLE                    title shown in the UI (default "Document Assistant")
    SYNC_VECTOR_STORE=true       restore the vector store from S3 at startup (deployment)
    CORS_ORIGINS                 comma-separated origins, only when the UI is served from another host
"""
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.clients import PROJECT_ROOT, app_params

FRONTEND_DIR = PROJECT_ROOT / "frontend"
APP_TITLE = os.getenv("APP_TITLE", "Document Assistant")
HEALTH_CACHE_SECONDS = 30          # the UI polls readiness; don't ping the LLM on every poll
logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    if os.getenv("SYNC_VECTOR_STORE", "").lower() in ("1", "true", "yes"):
        from experiment.prepare_vector_store import prepare
        await run_in_threadpool(prepare, False)
    # imported only now, after the store is on disk: opens Chroma and compiles the graph once
    from app import rag_workflow_with_guardrails  # noqa: F401
    yield
    from app.rag_workflow import flush
    flush()


app = FastAPI(title=APP_TITLE, version="1.0.0", lifespan=lifespan)

if os.getenv("CORS_ORIGINS"):
    app.add_middleware(CORSMiddleware, allow_origins=os.environ["CORS_ORIGINS"].split(","),
                       allow_methods=["GET", "POST"], allow_headers=["*"])


# ---------------------------------------------------------------- schemas
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None


class Source(BaseModel):
    title: str
    url: str = ""
    document: str
    page: int | None = None
    snippet: str = ""


class Guardrail(BaseModel):
    status: str                    # ok | blocked | refrain
    stage: str | None = None       # input | retrieval | output
    reason: str = ""
    warnings: list[str] = []


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    guardrail: Guardrail
    session_id: str
    prompt_version: int | None = None
    latency_ms: int


# ---------------------------------------------------------------- helpers
_health_cache: dict[str, tuple[float, dict]] = {}


def cached(name: str, check) -> dict:
    hit = _health_cache.get(name)
    if hit and time.time() - hit[0] < HEALTH_CACHE_SECONDS:
        return hit[1]
    result = check()
    _health_cache[name] = (time.time(), result)
    return result


def respond(result: dict) -> JSONResponse:
    return JSONResponse(result, status_code=200 if result["status"] == "ok" else 503)


def to_sources(docs) -> list[Source]:
    seen, sources = set(), []
    for d in docs:
        m = d.metadata or {}
        key = (m.get("source"), m.get("page"))
        if key in seen:
            continue
        seen.add(key)
        sources.append(Source(title=m.get("title") or m.get("source", "Document"), url=m.get("url", ""),
                              document=m.get("source", ""), page=m.get("page"),
                              snippet=" ".join(d.page_content.split())[:300]))
    return sources


def check_retriever(deep: bool = False) -> dict:
    from app import vector_store as vs
    started = time.perf_counter()
    try:
        count = vs.collection.count()
        complete = bool((vs.collection.metadata or {}).get("complete"))
        result = {"status": "ok" if complete and count > 0 else "down", "collection": vs.COLLECTION_NAME,
                  "chunks": count, "complete": complete}
        if deep and result["status"] == "ok":
            hits = vs.get_vector_store().similarity_search("health check", k=1)
            result["search"] = "ok" if hits else "no results"
            if not hits:
                result["status"] = "down"
    except Exception as e:
        result = {"status": "down", "error": f"{type(e).__name__}: {e}"}
    result["latency_ms"] = int((time.perf_counter() - started) * 1000)
    return result


def check_generator() -> dict:
    from langchain_openai import ChatOpenAI
    from app.rag_workflow import get_system_prompt
    started = time.perf_counter()
    result = {"model": app_params.llm}
    try:
        ChatOpenAI(model=app_params.llm, max_tokens=1, timeout=15, max_retries=0).invoke("ping")
        result["llm"] = "ok"
    except Exception as e:
        result["llm"] = f"down: {type(e).__name__}: {e}"
    try:
        prompt = get_system_prompt()
        result["prompt"] = f"ok ({app_params.prompt_name} v{prompt.version}, label {app_params.prompt_label})"
    except Exception as e:
        result["prompt"] = f"down: {type(e).__name__}: {e}"
    result["status"] = "ok" if result["llm"] == "ok" and result["prompt"].startswith("ok") else "down"
    result["latency_ms"] = int((time.perf_counter() - started) * 1000)
    return result


_documents: list[dict] | None = None


def list_documents() -> list[dict]:
    global _documents
    if _documents is None:
        from app import vector_store as vs
        docs: dict[str, dict] = {}
        for m in vs.collection.get(include=["metadatas"])["metadatas"]:
            m = m or {}
            name = m.get("source", "unknown")
            d = docs.setdefault(name, {"document": name, "title": m.get("title") or name,
                                       "url": m.get("url", ""), "pages": 0, "chunks": 0})
            d["chunks"] += 1
            d["pages"] = max(d["pages"], int(m.get("page") or 0))
        _documents = sorted(docs.values(), key=lambda d: d["title"].lower())
    return _documents


# ---------------------------------------------------------------- routes
@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    from app.rag_workflow_with_guardrails import answer
    session_id = req.session_id or str(uuid.uuid4())
    started = time.perf_counter()
    try:
        out = await run_in_threadpool(answer, req.message.strip(), session_id=session_id, tags=["api"])
    except Exception as e:
        logger.exception("chat failed")
        raise HTTPException(status_code=502, detail=f"Could not answer right now ({type(e).__name__}).") from e
    blocked = out["guardrail_status"] != "ok"
    return ChatResponse(
        answer=out["response"] or "",
        sources=[] if blocked else to_sources(out["retrieved_docs"]),
        guardrail=Guardrail(status=out["guardrail_status"], stage=out["guardrail_stage"],
                            reason=out["guardrail_reason"] if blocked else "",
                            warnings=[str(w) for w in out["guardrail_warnings"]]),
        session_id=session_id,
        prompt_version=out["prompt_version"],
        latency_ms=int((time.perf_counter() - started) * 1000),
    )


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/api/health/retriever")
async def health_retriever(deep: bool = Query(False, description="also run a real similarity search")):
    if deep:
        return respond(await run_in_threadpool(check_retriever, True))
    return respond(await run_in_threadpool(cached, "retriever", check_retriever))


@app.get("/api/health/generator")
async def health_generator(fresh: bool = Query(False, description="skip the 30 s cache and ping the LLM now")):
    if fresh:
        result = await run_in_threadpool(check_generator)
        _health_cache["generator"] = (time.time(), result)
        return respond(result)
    return respond(await run_in_threadpool(cached, "generator", check_generator))


@app.get("/api/health/ready")
async def health_ready():
    retriever = await run_in_threadpool(cached, "retriever", check_retriever)
    generator = await run_in_threadpool(cached, "generator", check_generator)
    ok = retriever["status"] == "ok" and generator["status"] == "ok"
    return respond({"status": "ok" if ok else "down", "retriever": retriever, "generator": generator})


@app.get("/api/info")
async def info() -> dict:
    from app import vector_store as vs
    docs = await run_in_threadpool(list_documents)
    return {"title": APP_TITLE, "llm": app_params.llm, "embedding_model": app_params.embedding_model,
            "collection": vs.COLLECTION_NAME, "documents": len(docs),
            "prompt": f"{app_params.prompt_name}@{app_params.prompt_label}"}


@app.get("/api/documents")
async def documents() -> list[dict]:
    return await run_in_threadpool(list_documents)


# local runs serve the UI from frontend/; in Docker the UI has its own nginx container
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="ui")
