import sys
from pathlib import Path
import tomllib

import pytest

from book_pipeline.harness import providers as p
from book_pipeline.harness.__main__ import effective_config, validate


def test_routes(monkeypatch):
    cfg=tomllib.loads(Path("configs/book_mixed.toml").read_text())
    validate(cfg)
    monkeypatch.setenv("BOOK_AUDIT_MODEL","step-5")
    actual=effective_config(cfg)
    assert actual["models"]["reader_b"]=="default"
    assert actual["models"]["layout"]=="step-5"
    assert p.needs_api(actual)
    assert p.for_stage("sdk",actual,"layout")=="sdk"
    assert p.route_key(actual,"reader_a")!=p.route_key(actual,"reader_b")
    cfg=tomllib.loads(Path("configs/book_acp.toml").read_text())
    validate(cfg)
    assert not p.needs_api(cfg)
    with p.connect(cfg,None) as client:
        assert p.for_stage(client,cfg,"arbiter").name=="antigravity"
    cfg["routes"]["wrong"]="codex"
    with pytest.raises(ValueError):
        validate(cfg)


def test_stdio(tmp_path,monkeypatch):
    script=tmp_path/"mock.py"
    script.write_text('''
import json,sys,os
assert "BOOK_AUDIT_KEY" not in os.environ
def send(**kw): print(json.dumps(dict(jsonrpc="2.0",**kw)),flush=True)
for line in sys.stdin:
    x=json.loads(line)
    if "method" not in x:
        assert x["result"]["outcome"]["outcome"]=="cancelled"
        send(id=4,result={"stopReason":"end_turn","usage":{"inputTokens":5,"outputTokens":7}})
        continue
    i=x["id"]
    if i==1:
        send(id=i,result={"protocolVersion":1,"agentCapabilities":{"promptCapabilities":{"image":True}}})
    if i==2:
        assert x["params"]["cwd"]==os.getcwd()
        send(id=i,result={"sessionId":"s","configOptions":[{"id":"model","currentValue":"a"}]})
    if i==3:
        assert x["params"]["value"]=="b"
        send(id=i,result={"configOptions":[{"id":"model","currentValue":"b"}]})
    if i==4:
        assert x["params"]["prompt"][-1]=={"type":"image","mimeType":"image/png","data":"YQ=="}
        for event,t in [("agent_thought_chunk","ignore"),("agent_message_chunk","{"),("agent_message_chunk","}")]:
            send(method="session/update",params={"sessionId":"s","update":{"sessionUpdate":event,"content":{"type":"text","text":t}}})
        send(id=50,method="session/request_permission",params={})
''')
    monkeypatch.setenv("BOOK_AUDIT_KEY","private")
    monkeypatch.setitem(p.COMMANDS,"codex",[sys.executable,str(script)])
    r=p.ACP({},"codex").create(model="b",messages=[dict(content=[
        {"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}}])])
    assert r.model=="b" and r.choices[0].message.content=="{}"
    assert r.usage.prompt_tokens==5


def test_no_external_images():
    with pytest.raises(p.ACPError):
        p.blocks([dict(content=[{"type":"image_url","image_url":{"url":"https://example.org/image.png"}}])])
