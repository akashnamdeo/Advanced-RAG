from typing import Literal

from pydantic import BaseModel


class RagAppConfig(BaseModel):

    prompt_name: str
    prompt_label: str
    llm: str
    embedding_model: str
    embedding_dimensions: int
    chunk_unit: Literal["chars", "tokens"]
    chunk_size: int
    chunk_overlap: int
    tokenizer_encoding: str
    collection_name: str
    search_type: str
    k: int
    rerank: bool
    fetch_k: int
    rerank_llm: str
    contextual_compression: bool
    compression_llm: str

    model_config = {"extra": "forbid"}


class FiltrationConfig(BaseModel):

    filtration_threshold: float
    max_quality_retries: int
    filtration_critic_model: str

    model_config = {"extra": "forbid"}


class EvolutionConfig(BaseModel):

    num_evolutions: int
    evolutions: dict[str, float]

    model_config = {"extra": "forbid"}


class ContextConstructionConfig(BaseModel):

    num_contexts: int
    neighbours: int
    cross_ratio: float
    seed: int

    model_config = {"extra": "forbid"}


class GoldenDatasetConfig(BaseModel):

    dataset_model: str
    max_goldens_per_context: int
    golden_dataset_filename: str
    output_dir: str
    max_tokens: int
    temperature: float
    filtration_config: FiltrationConfig
    evolution_config: EvolutionConfig
    context_construction_config: ContextConstructionConfig

    model_config = {"extra": "forbid"}


class EvaluationDatasetConfig(BaseModel):

    evaluation_dataset_filename: str

    model_config = {"extra": "forbid"}


class AsyncConfig(BaseModel):

    throttle_value: int
    max_concurrent: int

    model_config = {"extra": "forbid"}


class DisplayConfig(BaseModel):

    results_dir: str
    report_dir: str

    model_config = {"extra": "forbid"}


class EvaluationConfig(BaseModel):

    judge_llm: str
    judge_max_tokens: int
    async_config: AsyncConfig
    display_config: DisplayConfig

    model_config = {"extra": "forbid"}

class GuardrailsConfig(BaseModel):

    guardrail_llm: str
    guardrail_max_tokens: int
    jailbreak_threshold: float
    pii_entities: list[str]
    topic_threshold: float
    valid_topics: list[str]
    retrieval_guard: bool
    injection_threshold: float
    max_reading_time: float

    model_config = {"extra": "forbid"}

class Params(BaseModel):

    rag_app: RagAppConfig
    guardrails: GuardrailsConfig
    golden_dataset: GoldenDatasetConfig
    evaluation_dataset: EvaluationDatasetConfig
    evaluation: EvaluationConfig

    model_config = {"extra": "forbid"}
