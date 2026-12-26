"""One writer process per run. A committed call reservation survives a crash."""
import hashlib
import json
import sqlite3
import threading
import time
from collections import Counter

from .workers import dumps


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Exhausted(Exception):
    pass


class Queue:
    def __init__(self, directory, config):
        self.directory = directory
        self.config = config
        self.lock = threading.Lock()
        self.next_time = 0
        self.db = sqlite3.connect(directory / "queue.sqlite", check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, record TEXT, state TEXT, detail TEXT);
            CREATE TABLE IF NOT EXISTS cache(
                key TEXT PRIMARY KEY, result TEXT);
            CREATE TABLE IF NOT EXISTS calls(
                id INTEGER PRIMARY KEY, job TEXT, stage TEXT, model TEXT,
                state TEXT, usage TEXT, created REAL);
        """)

    def seed(self, records):
        with self.db:
            self.db.executemany("INSERT INTO jobs VALUES (?, ?, 'pending', '{}')",
                                [(r["id"], dumps(r)) for r in records])

    def update(self, record, state, detail):
        with self.lock, self.db:
            self.db.execute("UPDATE jobs SET state=?, detail=? WHERE id=?",
                            (state, dumps(detail), record["id"]))

    def pending(self, priority):
        jobs = [json.loads(row[0]) for row in self.db.execute(
            "SELECT record FROM jobs WHERE state NOT IN ('agreement','disputed') ORDER BY rowid")]
        return sorted(jobs, key=lambda r: r["expected"] != priority)

    def cached(self, key):
        with self.lock:
            row = self.db.execute("SELECT result FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def reserve(self, job, stage, model, cap):
        with self.lock, self.db:
            if self.db.execute("SELECT count(*) FROM calls").fetchone()[0] >= cap:
                raise Exhausted
            now = time.monotonic()
            delay = max(0, self.next_time - now)
            self.next_time = now + delay + 60 / self.config["rpm"]
            call = self.db.execute("INSERT INTO calls(job,stage,model,state,usage,created) "
                                   "VALUES (?,?,?,'reserved','{}',?)",
                                   (job, stage, model, time.time())).lastrowid
        time.sleep(delay)
        return call

    def finish(self, call, state, usage, key, result=None):
        with self.lock, self.db:
            self.db.execute("UPDATE calls SET state=?,usage=? WHERE id=?", (state, dumps(usage), call))
            if result is not None:
                self.db.execute("INSERT OR IGNORE INTO cache VALUES (?,?)", (key, dumps(result)))

    def export(self):
        states, stages, tokens = Counter(), Counter(), Counter()
        providers = Counter()
        errors, missing, unpriced, estimate = Counter(), 0, 0, 0
        for model, stage, state, raw in self.db.execute("SELECT model,stage,state,usage FROM calls"):
            stages[stage] += 1
            if state != "ok":
                errors[state] += 1
            usage = json.loads(raw)
            providers[usage.get('provider','openai')] += 1
            if usage.get("input") is None or usage.get("output") is None:
                missing += 1
                continue
            price = self.config["prices"].get(model)
            if not price:
                unpriced += 1
            for side in ("input", "output"):
                tokens[side] += usage[side]
                if price:
                    estimate += usage[side] * price[side] / 1_000_000
        with (self.directory / "audit.tmp").open("w", encoding="utf-8") as output:
            for raw, state, detail in self.db.execute("SELECT record,state,detail FROM jobs ORDER BY rowid"):
                states[state] += 1
                print(dumps({**json.loads(raw), **json.loads(detail), "status": state}), file=output)
        (self.directory / "audit.tmp").replace(self.directory / "audit.jsonl")
        report = dict(states=states, providers=providers, calls=sum(stages.values()), stages=stages, errors=errors,
                      tokens=tokens, missing_usage=missing, unpriced=unpriced,
                      estimated_cost=None if missing or unpriced else estimate)
        if self.config.get("mode") == "visual":
            from .visual import export_blocks
            report["blocks"] = export_blocks(self.directory)
        (self.directory / "summary.tmp").write_text(dumps(report)+"\n", encoding="utf-8")
        (self.directory / "summary.tmp").replace(self.directory / "summary.json")
        return report
