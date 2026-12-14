"""Print a version of the system prompt from Langfuse.

    uv run python src/app/load_system_prompt.py                  # label from params.yaml (production)
    uv run python src/app/load_system_prompt.py --label latest
    uv run python src/app/load_system_prompt.py --version 2
"""
import argparse

from langfuse import get_client

from app.clients import app_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default=None)
    ap.add_argument("--version", type=int, default=None)
    args = ap.parse_args()

    kwargs = {"version": args.version} if args.version else {"label": args.label or app_params.prompt_label}
    prompt = get_client().get_prompt(name=app_params.prompt_name, type="text", **kwargs)
    print(f"version: {prompt.version}\nlabels:  {prompt.labels}\nconfig:  {prompt.config}\n\n{prompt.prompt}")


if __name__ == "__main__":
    main()
