import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from book_pipeline.harness import visual
from book_pipeline.harness.runner import run
from book_pipeline.harness.store import Queue, sha
from book_pipeline.harness.__main__ import effective_config


def response(data,model):
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
        message=SimpleNamespace(content=json.dumps(data)))],model=model)


@pytest.fixture
def setup(tmp_path,monkeypatch):
    fitz = pytest.importorskip("fitz")
    path = tmp_path/"example.pdf"
    with fitz.open() as doc:
        for label in ("first","second"):
            doc.new_page(width=200,height=300).insert_text((25,120),label)
        doc.save(path)
    (tmp_path/"inventory.json").write_text(json.dumps([dict(file=path.name,sha256=sha(path))]))
    monkeypatch.setattr(visual,"source_path",lambda book:path)
    out = tmp_path/"run"
    cfg = dict(mode="visual",base_url="https://example.org",prices={},workers=1,retries=0,
               models={s:s for s in visual.STAGES},rpm=100000)
    visual.prepare_pages(tmp_path,out,cfg,"zhou_shibian",1,2)
    queue = Queue(out,cfg)
    try:
        yield queue,Mock()
    finally:
        queue.db.close()


LAYOUT = {"blocks":[{"spans":[[1,300,950],[2,30,500]],"complete":True}]}
A = dict(kind="problem",number="2",text=r"试证 $\bigcap A_n$。",complete=True)
B = dict(A,text=r"试证 $\bigcup A_n$。")
OK = {"ok":True,"evidence":"complete"}


def test_dispute_reads_higher_resolution_and_resumes(setup):
    q,client = setup
    create = client.chat.completions.create
    create.side_effect = [response(LAYOUT,"layout"),response(A,"a"),response(B,"b"),
                          response(dict(A,decision="a",evidence="cap"),"judge"),response(OK,"text")]
    assert run(q,client,3,"rank")["states"] == {"paused":1}
    result = run(q,client,5,"rank")
    assert result["blocks"] == {"review":1}
    assert result["calls"] == 5
    content = [c.kwargs["messages"][1]["content"] for c in create.call_args_list]
    assert content[1]==content[2] and len(content[1])==2
    from book_pipeline.harness.providers import blocks
    for call,stage in zip(create.call_args_list,visual.STAGES,strict=True):
        messages=call.kwargs["messages"]
        text=messages[0]["content"]
        assert messages[0]["role"]=="system"
        assert visual.skills.instructions(stage) in text
        assert blocks(messages)[1]["text"]==text
        if stage.startswith("reader"):
            assert "dispute-resolution" not in text and A["text"] not in text
    assert all(part["type"]=="image_url" for part in content[2])
    assert content[3][0]!=content[1][0] and content[3][-1]["type"]=="text"
    assert json.loads(content[4])==A
    assert not (q.directory/"problem.jsonl").read_text()
    block=json.loads((q.directory/"audit.jsonl").read_text())["blocks"][0]
    assert "math_tokens" in block["diff"]["issues"]
    assert block["source_pages"]==[1,2]
    assert run(q,client,7,"rank")["calls"]==5


@pytest.mark.parametrize("model,expected",[("a","review"),("b","problem")])
def test_same_reported_model_not_independent(setup,model,expected):
    q,client=setup
    client.chat.completions.create.side_effect = [
        response(LAYOUT,"layout"),response(A,"a"),response(A,model),response(OK,"text")]
    assert run(q,client,4,"rank")["blocks"]=={expected:1}
    assert json.loads((q.directory/(expected+".jsonl")).read_text())["needs_review"]


def test_out_of_bounds(setup):
    q,client=setup
    client.chat.completions.create.return_value=response(
        {"blocks":[{"spans":[[3,10,20]],"complete":True}]},"layout")
    result = run(q,client,4,"rank")
    assert result["states"]=={"failed":1} and result["calls"]==1


def test_override_per_reader(setup,monkeypatch):
    q,_=setup
    monkeypatch.setenv("BOOK_AUDIT_MODEL","common")
    monkeypatch.setenv("BOOK_AUDIT_READER_B","second")
    assert effective_config(q.config)["models"]["reader_b"]=="second"
    assert q.config["models"]["reader_b"]=="reader_b"


def test_missing_lines_and_pages():
    images = [dict(page=44,lines=[[.2,.22],[.6,.62]]),dict(page=45,lines=[])]
    gaps = visual.coverage_gaps(images,[{"spans":[[1,100,300]]}])
    assert gaps==[{"page":44,"uncovered":[610]},{"page":45,"uncovered":[]}]
