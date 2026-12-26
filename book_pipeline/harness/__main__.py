"""Create frozen review runs, issue a dsh workflow request, or execute the queue."""
import argparse
import asyncio
from .providers import ACP, COMMANDS, needs_api, provider, connect
import fcntl
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import tomllib
from pathlib import Path

from ..quality_audit import BOOK_INDEX
from .runner import prepare, run, version
from . import skills
from .store import Queue
from .workers import dumps


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def workflow(directory, books, cap):
    if not re.fullmatch(r"runs/books/[a-zA-Z0-9_-]+", str(directory)):
        raise ValueError("Use runs/books/<run_name> for dsh")
    script = Path(__file__).parents[1] / "workflows" / "book_review.js"
    return {"meta": {"name": "book-review", "description": "数学书 OCR 与题目边界复核",
                     "phases": [{"title": t} for t in ("书籍分析", "批量审核", "质量复核")]},
            "args": {"dir": str(directory), "books": books, "maxCalls": cap, "skills": skills.roles()},
            "script": script.read_text(encoding="utf-8")}


def stages(cfg):
    if cfg.get("mode") == "visual":
        from .visual import STAGES
        return STAGES
    return ("text", "vision", "structure", "comparison", "judge")


def validate(cfg):
    names = {*COMMANDS, "openai"}
    if cfg.get("provider","openai") not in names or any(
        s not in stages(cfg) or v not in names for s,v in cfg.get("routes",{}).items()
    ):
        raise ValueError("Unknown provider or stage")
    for name,opts in cfg.get("acp",{}).items():
        if name not in COMMANDS or set(opts)-{"timeout"} or not 0<opts.get("timeout",180)<=3600:
            raise ValueError("Invalid ACP settings")
    if all(provider(cfg,s)!="openai" for s in stages(cfg)):
        cfg.setdefault("model","default")
    base_url = cfg.get("base_url", "")
    if any(provider(cfg,s)=="openai" for s in stages(cfg)) and (not isinstance(base_url,str) or not base_url.startswith(("https://","http://"))):
        raise ValueError("base_url must be an HTTP(S) URL")
    if base_url.startswith("http://") and not base_url.startswith(("http://localhost", "http://127.0.0.1")):
        raise ValueError("Custom endpoints must use HTTPS")
    if "key_env" in cfg and (not isinstance(cfg["key_env"], str) or not cfg["key_env"]):
        raise ValueError("key_env must be a non-empty environment variable name")
    if "model" in cfg and (not isinstance(cfg["model"], str) or not cfg["model"]):
        raise ValueError("model must be a non-empty string")
    if cfg.get("model"):
        models = dict(cfg.get("models", {}))
        for stage in stages(cfg):
            if not models.get(stage):
                models[stage] = cfg["model"]
        cfg["models"] = models
    if not (1 <= cfg["workers"] <= 32 and cfg["rpm"] > 0 and 0 <= cfg["retries"] <= 5):
        raise ValueError("Invalid limits")
    for stage in stages(cfg):
        if not cfg["models"][stage]:
            raise ValueError("Missing model " + stage)
    for price in cfg["prices"].values():
        for key in ("input", "output"):
            if not math.isfinite(price[key]) or price[key] < 0:
                raise ValueError("Invalid price")


def effective_config(snapshot):
    """Apply explicit environment overrides without mutating the frozen snapshot."""
    cfg = dict(snapshot)
    if os.getenv("BOOK_AUDIT_BASE_URL"):
        cfg["base_url"] = os.environ["BOOK_AUDIT_BASE_URL"]
    if os.getenv("BOOK_AUDIT_KEY_ENV"):
        cfg["key_env"] = os.environ["BOOK_AUDIT_KEY_ENV"]
    if os.getenv("BOOK_AUDIT_MODEL"):
        cfg["model"] = os.environ["BOOK_AUDIT_MODEL"]
        cfg["models"] = {s: cfg["model"] if provider(cfg,s)=="openai" else snapshot["models"][s] for s in stages(cfg)}
    if cfg.get("mode") == "visual":
        cfg["models"] = dict(cfg["models"])
        for name in stages(cfg):
            if override := os.getenv("BOOK_AUDIT_" + name.upper()):
                cfg["models"][name] = override
    validate(cfg)
    return cfg


def resolve_key(cfg):
    """Resolve credentials without ever logging or persisting the secret.

    Custom endpoints default to BOOK_AUDIT_KEY. Set key_env explicitly to reuse
    DEEPSEEK_API_KEY (or another variable) with a non-official endpoint.
    """
    key_env = cfg.get("key_env")
    if key_env:
        return os.getenv(key_env)
    if cfg.get("base_url") == "https://api.deepseek.com":
        return os.getenv("DEEPSEEK_API_KEY") or os.getenv("BOOK_AUDIT_KEY")
    return os.getenv("BOOK_AUDIT_KEY")


def launch(out, payload):
    binary = shutil.which("dsh") or "/Applications/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh"
    if not Path(binary).is_file():
        raise SystemExit("dsh unavailable. workflow.json was generated for the desktop workflow tool.")
    prompt = ("请使用 DeepSeek 原生多智能体 workflow 工具，严格按以下 JSON 参数原样调用一次。"
              "禁止自行执行 shell 或更换脚本。工具不可用时停止。返回完整 JSON 结果。\n" + dumps(payload))
    with (out / "orchestrator.log").open("a", encoding="utf-8") as log:
        result = subprocess.run([binary, "headless", "-"], input=prompt, text=True, stdout=log)
    if result.returncode:
        return result.returncode
    # Agent output is advisory. Verify completion against committed queue state.
    with sqlite3.connect((out / "queue.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        states = dict(db.execute("SELECT state,count(*) FROM jobs GROUP BY state"))
    print(dumps(states))
    return 0 if states and not set(states) - {"agreement", "disputed"} else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    probe = commands.add_parser("probe")
    probe.add_argument("--provider", choices=COMMANDS)
    probe.add_argument("--session", action="store_true")
    show = commands.add_parser("skills")
    show.add_argument("--stage",choices=sorted(skills.ROUTES))
    init = commands.add_parser("prepare")
    init.add_argument("--root", type=Path, default=Path("runs/books"))
    init.add_argument("--config", type=Path, default=Path("configs/book_harness.toml"))
    init.add_argument("--book", choices=BOOK_INDEX)
    init.add_argument("--id")
    init.add_argument("--pending", action="store_true", help="Read the rebuild review queues")
    init.add_argument("--kind", choices=["problem", "body"])
    init.add_argument("--limit", type=positive, default=1)
    pages = commands.add_parser("pages", help="Image-first extraction from consecutive PDF pages")
    pages.add_argument("--root", type=Path, default=Path("runs/books-v2"))
    pages.add_argument("--config", type=Path, default=Path("configs/book_visual.toml"))
    pages.add_argument("--book", required=True, choices=BOOK_INDEX)
    pages.add_argument("--start", type=positive, required=True)
    pages.add_argument("--end", type=positive)
    execute = commands.add_parser("run")
    execute.add_argument("--priority", choices=["problem", "body", "rank"], default="rank")
    generate = commands.add_parser("workflow")
    generate.add_argument("--launch", action="store_true", help="Send workflow to dsh headless and run live calls")
    status = commands.add_parser("status")
    for cmd in (init, pages, execute, generate, status):
        cmd.add_argument("--out", type=Path, required=True)
    for cmd in (execute, generate):
        cmd.add_argument("--max-calls", type=positive, required=True)
    execute.add_argument("--live", action="store_true", required=True)
    args = parser.parse_args()
    if args.action == "skills":
        print(skills.instructions(args.stage) if args.stage else
              dumps(dict(stages=skills.ROUTES, sha256=skills.manifest())))
        return 0
    if args.action=="probe":
        errors = 0
        for name in ([args.provider] if args.provider else COMMANDS):
            try:
                result = asyncio.run(ACP({"acp":{name:{"timeout":30}}},name).request(
                    probe="session" if args.session else "init"))
                print(dumps(dict(provider=name,**result)),flush=True)
            except Exception as exc:
                errors += 1
                print(dumps(dict(provider=name,error=type(exc).__name__,detail=str(exc)[:160])),flush=True)
        return int(bool(errors))
    out = args.out
    if args.action in ("prepare","pages"):
        cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
        validate(cfg)
        if (cfg.get("mode") == "visual") != (args.action=="pages"):
            parser.error("Choose a configuration for this mode")
        if args.action == "pages":
            from .visual import prepare_pages
            print(dumps(prepare_pages(args.root,args.out,cfg,args.book,args.start,args.end or args.start)))
            return 0
        print(dumps(prepare(args.root, out, cfg, args.limit, args.book, args.id, args.kind, args.pending)))
        return 0

    snapshot = json.loads((out / "run.json").read_text(encoding="utf-8"))
    cfg = effective_config(snapshot["config"])
    if args.action == "workflow":
        if snapshot.get("skills") and snapshot["skills"] != skills.manifest():
            parser.error("Skill version changed. Prepare a new snapshot.")
        payload = workflow(out, snapshot["books"], args.max_calls)
        (out / "workflow.json").write_text(dumps(payload), encoding="utf-8")
        print(out / "workflow.json")
        if args.launch:
            if needs_api(cfg) and not resolve_key(cfg):
                parser.error("Missing model key for queue execution; set key_env or BOOK_AUDIT_KEY")
            if snapshot["version"] != version():
                parser.error("Worker version changed. Prepare a new snapshot.")
            return launch(out, payload)
        return 0
    if not (out / "queue.sqlite").is_file():
        parser.error("Missing queue")
    with (out / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Run in progress. Inspect queue.sqlite read-only.")
        queue = Queue(out, cfg)
        try:
            if args.action == "status":
                print(dumps(queue.export()))
                return 0
            if snapshot["version"] != version():
                parser.error("Worker version changed. Prepare a new snapshot.")
            validate(cfg)
            key = resolve_key(cfg) if needs_api(cfg) else None
            if needs_api(cfg) and not key:
                parser.error("Set the environment variable named by key_env, or BOOK_AUDIT_KEY")
            with connect(cfg,key) as client:
                report = run(queue, client, args.max_calls, args.priority)
            print(dumps(report))
            return 2 if set(report["states"]) - {"agreement", "disputed"} else 0
        finally:
            queue.db.close()


if __name__ == "__main__":
    raise SystemExit(main())
