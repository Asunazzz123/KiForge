from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import load_config
from .fetch import fetch_urls
from .io import assert_output_separate, atomic_json, commit_output, prepare_output, write_jsonl
from .pipeline import run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pretrain-data", description="Auditable pretraining-data pipeline")
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="Run the complete ingestion-to-evaluation pipeline")
    build.add_argument("--config", required=True)
    build.add_argument("--output", help="Override run.output")
    build.add_argument("--limit", type=int, help="Override run.max_documents")
    build.add_argument("--overwrite", action="store_true")
    fetch = subparsers.add_parser("fetch", help="Fetch URL lists to raw JSONL only")
    fetch.add_argument("--config", required=True)
    fetch.add_argument("--output", required=True)
    fetch.add_argument("--overwrite", action="store_true")
    validate = subparsers.add_parser("validate-config", help="Validate TOML without reading sources")
    validate.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "validate-config":
            print(json.dumps({"valid": True, "sources": len(config["sources"])}, indent=2))
        elif args.command == "fetch":
            url_paths = [Path(source["path"]) for source in config["sources"] if source["type"] == "urls"]
            if not url_paths:
                raise ValueError("fetch requires at least one source with type='urls'")
            destination = Path(args.output).expanduser().absolute()
            assert_output_separate(destination, url_paths + [args.config])
            staging = prepare_output(destination, args.overwrite)
            documents, stats = fetch_urls(url_paths, config)
            write_jsonl(staging / "raw.jsonl.gz", [
                {"id": doc.doc_id, "text": doc.text, "html": doc.html, "url": doc.url,
                 "source": doc.source, "timestamp": doc.timestamp} for doc in documents
            ])
            atomic_json(staging / "fetch_stats.json", stats)
            commit_output(staging, destination, args.overwrite)
            print(json.dumps(stats, indent=2))
        else:
            if args.output:
                config["run"]["output"] = args.output
            if args.limit is not None:
                if args.limit < 1:
                    raise ValueError("--limit must be positive")
                config["run"]["max_documents"] = args.limit
            report = run_pipeline(config, Path(config["run"]["output"]), args.overwrite)
            print(json.dumps({"output": str(Path(config["run"]["output"]).resolve()), "funnel": report["funnel"]}, indent=2))
        return 0
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
