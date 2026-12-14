"""RAG flow WITHOUT guardrails (LangGraph) - used for EVALUATION.

    START -> retrieve -> augmentation -> generation -> END

Used by src/evals/generate_eval_dataset.py (and the experiment pipeline) so the 7 metrics
score the RAG itself: no question is blocked or rewritten by a guardrail, and no guardrail
LLM calls are paid for. The serving flow with guardrails is rag_workflow_with_guardrails.py;
both share the same retrieve / augmentation / generation nodes defined here.

Each answer() call is one Langfuse trace (root span "rag-answer" + LangGraph/LangChain
child spans) with the generation linked to the Langfuse prompt version.

    uv run python -m app.rag_workflow "What percentage of positive pairs does Syn2DRE select?"
"""
import sys
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langfuse import get_client, propagate_attributes
from langfuse.langchain import CallbackHandler
from langgraph.graph import END, START, StateGraph

from app.clients import app_params, get_llm
from app.vector_store import get_retriever

langfuse = get_client()


def get_system_prompt():
    """System prompt from Langfuse by name + label (params.yaml). Cached ~60 s by the SDK."""
    return langfuse.get_prompt(name=app_params.prompt_name, type="text", label=app_params.prompt_label)


def flush():
    # short-lived scripts must flush, or the last traces never reach Langfuse
    langfuse.flush()


class RAGState(TypedDict, total=False):
    query: str
    retrieved_docs: list[Document]
    context: str
    prompt: ChatPromptTemplate
    prompt_version: int
    response: str


# ---------------------------------------------------------------- shared nodes
def retrieve(state: RAGState) -> dict:
    # vector search (+ reranker + contextual compression, per params.yaml)
    docs = get_retriever().invoke(state["query"])
    return {"retrieved_docs": docs, "context": "\n\n".join(d.page_content for d in docs)}


def augmentation(state: RAGState) -> dict:
    system_prompt = get_system_prompt()
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt.prompt),
        ("human", "context: {context}\n\nquery: {query}"),
    ])
    prompt.metadata = {"langfuse_prompt": system_prompt}  # links the generation to the prompt version
    return {"prompt": prompt, "prompt_version": system_prompt.version}


def generation(state: RAGState) -> dict:
    chain = state["prompt"] | get_llm() | StrOutputParser()
    return {"response": chain.invoke({"context": state["context"], "query": state["query"]})}


# ---------------------------------------------------------------- graph
builder = StateGraph(RAGState)
builder.add_node("retrieve", retrieve)
builder.add_node("augmentation", augmentation)
builder.add_node("generation", generation)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "augmentation")
builder.add_edge("augmentation", "generation")
builder.add_edge("generation", END)
graph = builder.compile()


def run_graph(app_graph, query: str, session_id: str | None = None, tags: list[str] | None = None,
              trace_name: str = "rag-answer") -> dict:
    """Invoke a compiled graph as one Langfuse trace; returns the final state."""
    with langfuse.start_as_current_observation(as_type="span", name=trace_name, input=query) as root:
        with propagate_attributes(session_id=session_id, trace_name=trace_name, tags=tags):
            state = app_graph.invoke({"query": query},
                                     config={"callbacks": [CallbackHandler()], "run_name": trace_name})
        root.update(output=state.get("response"))
    return state


def answer(query: str, session_id: str | None = None, tags: list[str] | None = None) -> dict:
    """Answer without guardrails. Returns {"response", "retrieved_docs", "prompt_version"}."""
    state = run_graph(graph, query, session_id=session_id, tags=tags)
    return {"response": state["response"], "retrieved_docs": state.get("retrieved_docs", []),
            "prompt_version": state.get("prompt_version")}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What percentage of positive pairs does Syn2DRE select?"
    out = answer(q)
    print(f"\nQ: {q}\nA: {out['response']}\n(prompt v{out['prompt_version']}, {len(out['retrieved_docs'])} chunks)")
    flush()
