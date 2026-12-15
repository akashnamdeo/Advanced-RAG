"""Push CI secrets and variables from .env to the GitHub repo (uses the GitHub CLI).

    uv run python utils/set_github_secrets.py --dry-run   # list what would be set (names only)
    uv run python utils/set_github_secrets.py             # set them
    uv run python utils/set_github_secrets.py --repo owner/name

Secret values are sent to `gh` through stdin, so they never appear in the
command line, the process list or this script's output.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values

ROOT_DIR = Path(__file__).resolve().parent.parent

# GitHub secret name -> .env key
SECRETS = {
    "OPENAI_API_KEY": "OPENAI_API_KEY",
    "LANGFUSE_PUBLIC_KEY": "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY": "LANGFUSE_SECRET_KEY",
    "DATABRICKS_HOST": "DATABRICKS_HOST",
    "DATABRICKS_TOKEN": "DATABRICKS_TOKEN",
    "AWS_ACCESS_KEY_ID": "CI_AWS_ACCESS_KEY_ID",          # github-ci IAM user, not personal keys
    "AWS_SECRET_ACCESS_KEY": "CI_AWS_SECRET_ACCESS_KEY",
}

# GitHub variable name -> .env key (non-secret settings)
VARIABLES = {
    "LANGFUSE_BASE_URL": "LANGFUSE_BASE_URL",
    "DATA_BUCKET": "DATA_BUCKET",
    "AWS_REGION": "AWS_REGION",
    "MLFLOW_TRACKING_URI": "MLFLOW_TRACKING_URI",
    "MLFLOW_EXPERIMENT_NAME": "MLFLOW_EXPERIMENT_NAME",
}


def gh(args: list[str], stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], input=stdin, text=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", help="owner/name (default: the repo of the current folder)")
    ap.add_argument("--env-file", default=str(ROOT_DIR / ".env"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if shutil.which("gh") is None:
        sys.exit("GitHub CLI not found. Install it (winget install GitHub.cli) and run: gh auth login")

    repo = args.repo
    if not repo:
        r = gh(["repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"])
        if r.returncode != 0:
            sys.exit(f"Could not detect the repo ({r.stderr.strip()}). Pass --repo owner/name")
        repo = r.stdout.strip()

    env = dotenv_values(args.env_file)
    missing = [key for key in {**SECRETS, **VARIABLES}.values() if not (env.get(key) or "").strip()]
    if missing:
        sys.exit(f"Missing or empty in {args.env_file}: {', '.join(missing)}")

    print(f"Repo: {repo}{'  (dry run)' if args.dry_run else ''}")
    failed = []
    for name, key in SECRETS.items():
        if args.dry_run:
            print(f"  secret   {name:<24} <- .env {key}")
            continue
        r = gh(["secret", "set", name, "--repo", repo], stdin=env[key].strip())
        print(f"  secret   {name:<24} {'ok' if r.returncode == 0 else 'FAILED: ' + r.stderr.strip()}")
        failed += [name] if r.returncode else []

    for name, key in VARIABLES.items():
        value = env[key].strip()
        if args.dry_run:
            print(f"  variable {name:<24} = {value}")
            continue
        r = gh(["variable", "set", name, "--body", value, "--repo", repo])
        print(f"  variable {name:<24} {'ok' if r.returncode == 0 else 'FAILED: ' + r.stderr.strip()}")
        failed += [name] if r.returncode else []

    if failed:
        sys.exit(f"\n{len(failed)} failed: {', '.join(failed)}")
    if not args.dry_run:
        print(f"\nDone. Check: gh secret list --repo {repo}  and  gh variable list --repo {repo}")


if __name__ == "__main__":
    main()