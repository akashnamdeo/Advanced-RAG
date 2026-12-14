import os
import yaml
from pathlib import Path

from dotenv import load_dotenv

from config.config_types import Params


# define the paths
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PARAMS_PATH = ROOT_DIR / "params.yaml"

# load .env here so model overrides are visible before the config is built
load_dotenv(ROOT_DIR / ".env")

# .env variable -> paths (section, ..., field) it overrides
ENV_OVERRIDES = {
    "CHAT_MODEL": [
        ("rag_app", "llm"),
        ("rag_app", "compression_llm"),
        ("rag_app", "rerank_llm"),
        ("guardrails", "guardrail_llm"),
        ("golden_dataset", "dataset_model"),
        ("golden_dataset", "filtration_config", "filtration_critic_model"),
        ("evaluation", "judge_llm"),
    ],
    "EMBEDDING_MODEL": [("rag_app", "embedding_model")],
}


def golden_dataset_path() -> Path:
    """<output_dir>/<golden_dataset_filename>.json, e.g. src/Golden/output/goldens.json."""
    g = params_config.golden_dataset
    return (ROOT_DIR / g.output_dir / g.golden_dataset_filename).with_suffix(".json")


# load the config file
def load_config(params_path: Path | str) -> Params:
    with open(params_path, "r") as file:
        yaml_config = yaml.safe_load(file)

    # model names in .env take precedence over params.yaml
    for env_var, fields in ENV_OVERRIDES.items():
        value = os.getenv(env_var)
        if value:
            for path in fields:
                node = yaml_config
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value.strip()

    # validate the params
    return Params.model_validate(obj=yaml_config, strict=True)


params_config = load_config(PARAMS_PATH)
