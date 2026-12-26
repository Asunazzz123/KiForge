import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..quality_audit import FORMAT, audit_inputs, collect, render, rows
from .providers import ACPError, provider, for_stage, route_key
from . import skills
from .store import Exhausted, Queue, sha
from .workers import disputes, dumps, invoke, request


def version():
    here = Path(__file__).parent
    files = [here / "workers.py", here / "runner.py", here.parent / "quality_audit.py"]
    files.extend([here / "visual.py", here / "providers.py"])
    return [sha(p) for p in files + [here/"skills.py"]] + list(skills.manifest().values())


def prepare(root, out, config, limit, book=None, record_id=None, kind=None, pending=False):
    inputs = audit_inputs(root, pending)
    hashes = {p.name: sha(p) for p in inputs}
    records = [r for r in collect(root, book, record_id, pending) if not kind or r["expected"] == kind][:limit]
    if not records:
        raise ValueError("No matching records")
    if any(sha(p) != hashes[p.name] for p in inputs):
        raise ValueError("Dataset changed during snapshot")
    out.mkdir(parents=True, exist_ok=False)
    books = sorted({r["book"] for r in records})
    for slug in books:
        group = [r for r in records if r["book"] == slug]
        pages = {r["pdf_page"]: r["text"] for r in rows(root / "pages" / f"{slug}.jsonl")}
        for r in group:
            start, end = min(r["source_pages"]), max(r["source_pages"])
            r.pop("status")
            r["context"] = {"previous_tail": pages.get(start-1, "")[-240:],
                            "first_page": pages[start], "next_head": pages.get(end+1, "")[:240]}
            if end != start:
                r["context"]["last_page"] = pages[end]
        brief = [{"id": r["id"], "chapter": r["chapter"], "kind": r["expected"],
                  "flags": list(r["flags"]), "pages": r["source_pages"]} for r in group[:25]]
        (out / f"{slug}.json").write_text(dumps(brief), encoding="utf-8")
    render(root, out, records)
    for r in records:
        for img in r["images"]:
            img["sha256"] = sha(out / img["file"])
    queue = Queue(out, config)
    try:
        queue.seed(records)
        report = queue.export()
    finally:
        queue.db.close()
    snapshot = dict(config=config, books=books, dataset=hashes, version=version(), skills=skills.manifest())
    (out / "run.json").write_text(dumps(snapshot), encoding="utf-8")
    return report


def transient(exc):
    status = getattr(exc, "status_code", 0) or 0
    return (status in (408, 429) or status >= 500 or isinstance(exc, (ValueError, TimeoutError))
            or type(exc).__name__ in ("APIConnectionError", "APITimeoutError"))


def evaluate(queue, client, record, cap):
    checks = {}
    detail = {"checks": checks}
    config = queue.config
    stage = "verify"
    try:
        queue.update(record, "running", detail)
        for image in record["images"]:
            if sha(queue.directory / image["file"]) != image["sha256"]:
                raise ValueError("Image checksum mismatch")
        for stage in ("text", "structure", "vision", "comparison", "judge"):
            if stage == "judge":
                detail["reasons"] = disputes(record, checks)
                if not detail["reasons"]:
                    break
            model = config["models"][stage]
            prompt, content = request(stage, record, checks, queue.directory)
            prompt += "\n\n" + skills.instructions(stage) + "\n\n"
            key = hashlib.sha256(dumps([route_key(config,stage), model, stage, prompt, FORMAT, content]).encode()).hexdigest()
            cached = queue.cached(key)
            if cached is not None:
                checks[stage] = cached
                continue
            for attempt in range(config["retries"] + 1):
                call = queue.reserve(record["id"], stage, model, cap)
                usage = {"provider":provider(config,stage)}
                try:
                    result = invoke(for_stage(client,config,stage), model, prompt, content, usage)
                    result["skills"] = list(skills.ROUTES[stage])
                    result["provider"] = provider(config,stage)
                except Exception as exc:
                    queue.finish(call, type(exc).__name__, usage, key)
                    if attempt == config["retries"] or not transient(exc):
                        raise
                    time.sleep(2**attempt)
                else:
                    queue.finish(call, "ok", usage, key, result)
                    checks[stage] = result
                    break
            queue.update(record, "running", detail)
        queue.update(record, "disputed" if detail["reasons"] else "agreement", detail)
    except Exhausted:
        queue.update(record, "paused", {**detail, "stage": stage})
    except Exception as exc:
        queue.update(record, "failed", {**detail, "stage": stage, "error": type(exc).__name__,
                                         "acp_error":str(exc) if isinstance(exc, ACPError) else None,
                                      "provider":provider(queue.config,stage),
                                      "http_status": getattr(exc, "status_code", None)})


def run(queue, client, cap, priority):
    if queue.config.get("mode") == "visual":
        from .visual import evaluate as evaluate_pages
        for record in queue.pending(priority):
            evaluate_pages(queue, client, record, cap)
        return queue.export()
    jobs = queue.pending(priority)
    with ThreadPoolExecutor(max_workers=queue.config["workers"]) as pool:
        list(pool.map(lambda record: evaluate(queue, client, record, cap), jobs))
    return queue.export()
