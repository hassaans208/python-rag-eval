"""Command-line entry point: `uv run rag-eval --golden fixtures/golden.json --base-url http://localhost:8000`."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from rag_eval.runner import format_summary_table, load_golden_set, run_eval


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the RAG golden-set evaluation against a live /api/ask endpoint."
    )
    parser.add_argument("--golden", default="fixtures/golden.json", help="Path to the golden eval JSON file.")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("RAG_API_URL", "http://localhost:8000"),
        help="Base URL of the laravel-rag-ollama API.",
    )
    parser.add_argument(
        "--tenant-key", default=os.environ.get("RAG_TENANT_KEY"), help="X-Tenant-Key header value."
    )
    parser.add_argument("--concurrency", type=int, default=5, help="Max concurrent in-flight requests.")

    return parser


def main() -> None:
    args = build_parser().parse_args()

    golden = load_golden_set(args.golden)
    summary = asyncio.run(run_eval(golden, args.base_url, args.tenant_key, args.concurrency))

    print(format_summary_table(summary))

    if summary.pass_rate < 100.0:
        sys.exit(1)


if __name__ == "__main__":
    main()
