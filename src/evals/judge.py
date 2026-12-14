"""Judge / generator model shared by the eval metrics.

gpt-4o-mini in OpenAI's strict structured-output (JSON-schema) mode sometimes
never closes the JSON and pads the reply until max_tokens
(LengthFinishReasonError). Reporting structured outputs and JSON mode as
unsupported makes DeepEval send a normal chat completion and parse the JSON
itself, which ends naturally. Same fix as src/Golden/generate_goldens.py.
"""
from deepeval.models import OpenAIModel

from app.clients import params_config_evaluation as eval_params


class PlainJSONOpenAIModel(OpenAIModel):

    def supports_structured_outputs(self):
        return False

    def supports_json_mode(self):
        return False


def get_judge(model_name: str | None = None) -> PlainJSONOpenAIModel:
    return PlainJSONOpenAIModel(
        model=model_name or eval_params.judge_llm,
        temperature=0,  # judges should be repeatable
        generation_kwargs={"max_tokens": eval_params.judge_max_tokens},
    )
