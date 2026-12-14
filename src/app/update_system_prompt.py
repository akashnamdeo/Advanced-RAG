"""Move a label onto a prompt version in Langfuse, e.g. promote v3 to production.

    uv run python src/app/update_system_prompt.py --version 3 --label production
"""
import argparse

from langfuse import get_client

from app.clients import app_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--label", default="production")
    args = ap.parse_args()

    get_client().update_prompt(name=app_params.prompt_name, version=args.version, new_labels=[args.label])
    print(f"'{app_params.prompt_name}' version {args.version} now has label '{args.label}'")


if __name__ == "__main__":
    main()
