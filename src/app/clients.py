from functools import lru_cache
from pathlib import Path
from logging import getLogger, StreamHandler, Formatter, INFO

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from config.parameter_config import params_config

# load the api keys
load_dotenv()

# load the application parameters
app_params = params_config.rag_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# create the logger
logger = getLogger(name="Rag App")
handler = StreamHandler()
logger.addHandler(handler)
logger.setLevel(INFO)
logger.propagate = False
formatter = Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(fmt=formatter)


# Shared chat model, created on first use so that
# building the vector store from pre-computed vectors needs no OPENAI_API_KEY.
@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    return ChatOpenAI(model=app_params.llm, temperature=0)

# evaluation / evaluation-dataset params (used by src/evals/)
params_config_evaluation = params_config.evaluation
params_config_evaluation_dataset = params_config.evaluation_dataset
