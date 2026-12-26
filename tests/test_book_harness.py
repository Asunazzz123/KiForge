import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from book_pipeline.harness.__main__ import workflow
from book_pipeline.harness.runner import run
from book_pipeline.harness.store import Queue, sha
from book_pipeline.harness.workers import JUDGE, VISION


@pytest.fixture
def queue(tmp_path):
    stages = ["text", "structure", "vision", "comparison", "judge"]
    q = Queue(tmp_path, dict(base_url="mock", models={stage:stage for stage in stages},
                             workers=3, rpm=100000, retries=0,
                             prices={s:dict(input=1, output=2) for s in stages}))
    yield q
    q.db.close()


def record(q, number="1"):
    path = q.directory / (number + ".png")
    path.write_bytes(number.encode())
    return dict(id=number, expected="problem", chapter="chapter", section="", context={},
                number=number, source_pages=[1], text="prove secret " + number,
                flags={}, images=[{"file":path.name, "sha256":sha(path)}])


def answer(model, messages):
    prompt, content = [x["content"] for x in messages]
    result = dict(kind="problem", verdict="ok", evidence="clear")
    if prompt.startswith(VISION):
        assert isinstance(content, list) and "secret" not in str(content)
        result.update(transcription="visual reading")
    if prompt.startswith(JUDGE):
        result.update(action="resegment")
    return SimpleNamespace(model="reported-" + model,
                           usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                           choices=[SimpleNamespace(finish_reason="stop",
                                   message=SimpleNamespace(content=json.dumps(result)))])


def api():
    client = Mock()
    client.chat.completions.create.side_effect = answer
    return client


def test_resume_and_judge(queue):
    r = record(queue)
    r["flags"]["body_heading"] = "definition"
    queue.seed([r])
    client = api()
    assert run(queue, client, 2, "rank")["states"] == {"paused": 1}
    reopened = Queue(queue.directory, queue.config)
    try:
        report = run(reopened, client, 5, "rank")
        assert report["states"] == {"disputed": 1}
        assert report["tokens"] == {"input":50,"output":25}
        assert report["estimated_cost"] == pytest.approx(.0001)
        assert run(reopened, client, 10, "rank") == report
    finally:
        reopened.db.close()
    assert client.chat.completions.create.call_count == 5
    result = json.loads((queue.directory / "audit.jsonl").read_text())
    assert result["checks"]["judge"]["action"] == "resegment"
    assert result["checks"]["judge"]["skills"] == ["dispute-resolution"]
    for call, name in zip(client.chat.completions.create.call_args_list,
                          ["math-verification","problem-segmentation","math-transcription",
                           "math-verification","dispute-resolution"], strict=True):
        system, user = call.kwargs["messages"]
        assert f"[Skill {name}]" in system["content"]
        assert "[Skill " not in str(user)
    assert result["checks"]["vision"]["reported_model"] == "reported-vision"


def test_parallel_budget_and_no_unneeded_judge(queue):
    queue.seed([record(queue, str(i)) for i in range(5)])
    client = api()
    assert run(queue, client, 6, "rank")["calls"] == 6
    report = run(queue, client, 20, "rank")
    assert report["states"] == {"agreement": 5}
    assert report["calls"] == 20
    assert "judge" not in report["stages"]


def test_failed_stage_retried_only(queue):
    queue.seed([record(queue)])
    client = api()
    def invalid(model, messages):
        result = answer(model, messages)
        if model == "vision":
            result.choices[0].finish_reason = "length"
        return result
    client.chat.completions.create.side_effect = invalid
    report = run(queue, client, 5, "rank")
    assert report["states"] == {"failed": 1}
    assert report["calls"] == 3
    assert report["tokens"]["input"] == 30
    report = run(queue, api(), 5, "rank")
    assert report["states"] == {"agreement": 1}
    assert report["stages"]["vision"] == 2


def test_retry_and_missing_usage(queue, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    queue.config["retries"] = 1
    queue.seed([record(queue)])
    client = api()
    client.chat.completions.create.side_effect = [TimeoutError()] + [
        answer(stage, [{"content":""},{"content":""}]) for stage in ("text","structure")]
    report = run(queue, client, 3, "rank")
    assert report["states"] == {"paused":1}
    assert report["missing_usage"] == 1 and report["estimated_cost"] is None
    assert report["errors"] == {"TimeoutError":1}


def test_changed_image(queue):
    r = record(queue)
    queue.seed([r])
    (queue.directory / "1.png").write_bytes(b"changed")
    report = run(queue, api(), 9, "rank")
    assert report["states"] == {"failed":1} and not report["calls"]


@pytest.mark.skipif(not shutil.which("node"), reason="requires Node.js")
def test_workflow_hooks():
    payload = workflow(Path("runs/books/demo"), ["zhou_shibian","stein_fourier"], 15)
    script = """
    const assert = require("node:assert/strict")
    const {script,args,meta} = JSON.parse(require("node:fs").readFileSync(0,"utf8"))
    const AsyncFunction = (async()=>{}).constructor
    const wf = new AsyncFunction("args","phase","parallel","agent",script)
    const phases = []
    const call = agent => wf(args,x=>phases.push(x),fs=>Promise.all(fs.map(f=>f())),agent)
    async function test(){
      const res = await call(async (prompt,opts) => {
        if (args.books.includes(opts.label)) {
          assert.ok(prompt.includes(args.skills.analyst))
          return {priority:"body",reason:"risk"}
        }
        if (opts.label==="执行队列") {
          assert.match(prompt,/--max-calls 15 --priority body$/)
          return {state:"partial"}
        }
        assert.ok(prompt.includes(opts.label==="争议复核" ? args.skills.reviewer : args.skills.supervisor))
        return "report"
      })
      assert.equal(res.batch.state,"partial")
      assert.equal(res.reviews.length,2)
      assert.deepEqual(phases,meta.phases.map(p=>p.title))
      await assert.rejects(call(async()=>null),/analysis incomplete/)
      args.dir="runs/books/foo;exit"
      await assert.rejects(call(async()=>null),/invalid run/)
    }
    test().catch(e=>{console.error(e);process.exitCode=1})
    """
    subprocess.run(["node", "-e", script], input=json.dumps(payload), text=True, check=True)


def test_headless_does_not_trust_claimed_completion(queue, monkeypatch):
    from book_pipeline.harness.__main__ import launch
    queue.seed([record(queue)])
    monkeypatch.setattr(shutil, "which", lambda _: "/bin/sh")
    def stub(cmd, **kwargs):
        assert cmd[1:] == ["headless", "-"]
        assert "book-review" in kwargs["input"]
        kwargs["stdout"].write("complete")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, "run", stub)
    payload = workflow(Path("runs/books/demo"), ["zhou_shibian"], 5)
    assert launch(queue.directory, payload) == 2
    run(queue, api(), 5, "rank")
    assert launch(queue.directory, payload) == 0


def test_openai_transport_snapshot(tmp_path):
    """Exercise serialization, live CLI mode and restart with a network-free transport."""
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    import tomllib
    from book_pipeline.harness.runner import version
    from book_pipeline.harness.__main__ import main
    from unittest.mock import patch
    cfg = tomllib.loads(Path("configs/book_harness.toml").read_text())
    cfg["rpm"] = 100000
    q = Queue(tmp_path, cfg)
    r = record(q)
    r["flags"] = {"suspect_symbols":"example"}
    q.seed([r])
    q.db.close()
    (tmp_path / "run.json").write_text(json.dumps(dict(config=cfg,version=version())))
    seen = []
    def handler(req):
        payload = json.loads(req.content)
        seen.append(payload["model"])
        result = answer(payload["model"], payload["messages"])
        return httpx.Response(200, json={"id":"test","model":result.model,"created":1,
            "object":"chat.completion","usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15},
            "choices":[{"index":0, "finish_reason":"stop","message":{"role":"assistant",
                        "content":result.choices[0].message.content}}]})
    factory = openai.OpenAI
    def client(**kwargs):
        return factory(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    with patch.object(openai,"OpenAI",client), patch.dict("os.environ",BOOK_AUDIT_KEY="fake"):
        for cap, code in [(2,2),(5,0),(5,0)]:
            with patch("sys.argv",["harness","run","--out",str(tmp_path),"--live","--max-calls",str(cap)]):
                assert main() == code
    assert seen == ["deepseek-flash"]*4 + ["deepseek-v4-pro"]
