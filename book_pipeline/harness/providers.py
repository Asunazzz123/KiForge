"""Stage routing and an isolated, one-turn ACP stdio client."""
import asyncio
import base64
import json
import os
import re
import shutil
import signal
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

BIN = Path(__file__).resolve().parents[2] / "tools/acp/node_modules/.bin"
COMMANDS = {"codex": ["codex-acp"], "claude": ["claude-agent-acp"],
            "antigravity": ["agy", "acp", "--sandbox", "--include-default-customizations=false"]}
OPENAI = "openai"


class ACPError(RuntimeError):
    pass


def provider(cfg, stage):
    return cfg.get("routes", {}).get(stage, cfg.get("provider", OPENAI))


def needs_api(cfg):
    return any(provider(cfg, stage) == OPENAI for stage in cfg["models"])


def route_key(cfg, stage):
    name = provider(cfg, stage)
    if name == OPENAI:
        return cfg["base_url"]
    return [name, cfg.get("acp", {}).get(name, {})]


def command(cfg, name):
    args = list(COMMANDS[name])
    if not shutil.which(args[0]) and (BIN / args[0]).is_file():
        args[0] = str(BIN / args[0])
    if not shutil.which(args[0]):
        raise ACPError(f"{name}: executable not found ({args[0]})")
    return args


def blocks(messages):
    result = [{"type":"text", "text":"Respond directly, no tools, file access or shell. Output only the requested JSON."}]
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            content = [{"type":"text","text":content}]
        for part in content:
            if part["type"]=="text":
                result.append({"type":"text","text":part["text"]})
            elif part["type"]=="image_url":
                match = re.fullmatch(r"data:(image/(?:png|jpeg|webp));base64,(.+)",part["image_url"]["url"])
                if not match:
                    raise ACPError("ACP only supports local inline images here")
                base64.b64decode(match[2],validate=True)
                result.append({"type":"image","mimeType":match[1],"data":match[2]})
            else:
                raise ACPError("unsupported ACP content")
    return result


class Connection:
    def __init__(self, process):
        self.proc = process
        self.seq = 0
        self.sid = None
        self.chunks = []
        self.model = None

    async def send(self, payload):
        self.proc.stdin.write((json.dumps({"jsonrpc":"2.0",**payload},ensure_ascii=False)+"\n").encode())
        await self.proc.stdin.drain()

    async def rpc(self, method, params):
        self.seq += 1
        await self.send(dict(id=self.seq,method=method,params=params))
        while True:
            raw = await self.proc.stdout.readline()
            if not raw:
                raise ACPError(f"{method}: agent closed stdio")
            try:
                obj = json.loads(raw)
            except ValueError:
                raise ACPError(f"{method}: invalid JSON-RPC frame") from None
            if "method" in obj:
                if "id" in obj:
                    if obj["method"] == "session/request_permission":
                        await self.send(dict(id=obj["id"],result={"outcome":{"outcome":"cancelled"}}))
                    else:
                        await self.send(dict(id=obj["id"],error={"code":-32601,"message":"Not supported"}))
                elif obj["method"]=="session/update" and obj["params"]["sessionId"]==self.sid:
                    update = obj["params"]["update"]
                    event = update["sessionUpdate"]
                    if event=="agent_message_chunk" and update["content"]["type"]=="text":
                        self.chunks.append(update["content"]["text"])
                    elif event=="config_option_update":
                        self.observe(update)
                    elif event=="tool_call":
                        raise ACPError("unexpected tool call in transcription")
                continue
            if obj.get("id")!=self.seq:
                raise ACPError("unexpected response id")
            if "error" in obj:
                code = obj["error"].get("code")
                kind = (obj["error"].get("data") or {})
                label = kind.get("errorKind") if isinstance(kind,dict) else None
                hint = "authentication required" if code==-32000 else (
                    label if label in ("model_not_found","rate_limit","authentication_error") else None)
                raise ACPError(f"{method}: RPC error {code}" + (f" ({hint})" if hint else ""))
            return obj["result"]

    def observe(self, info):
        opt = next((o for o in info.get("configOptions") or [] if o.get("category")=="model"
                    or o.get("id")=="model"), None)
        self.model = (opt or {}).get("currentValue") or (info.get("models") or {}).get("currentModelId") or self.model
        return opt

    async def turn(self, cwd, model, prompt, probe):
        init = await self.rpc("initialize",dict(protocolVersion=1,clientCapabilities={},
                                                 clientInfo=dict(name="book-harness",version="1.0")))
        if init["protocolVersion"]!=1:
            raise ACPError("unsupported ACP version")
        images = bool(init.get("agentCapabilities",{}).get("promptCapabilities",{}).get("image"))
        info = dict(agent=init.get("agentInfo",{}).get("name"),images=images,protocol=1)
        if probe=="init":
            return info
        if not images and any(p["type"]=="image" for p in prompt):
            raise ACPError("agent did not advertise image input")
        session = await self.rpc("session/new",dict(cwd=cwd,mcpServers=[]))
        self.sid = session["sessionId"]
        option = self.observe(session)
        if probe:
            return dict(info,model=self.model)
        if model!="default" and model!=self.model:
            if option:
                selected = await self.rpc("session/set_config_option",
                    dict(sessionId=self.sid,configId=option["id"],value=model))
                self.observe(selected)
                if self.model!=model:
                    raise ACPError("model selection not confirmed")
            elif session.get("models"):
                await self.rpc("session/set_model",dict(sessionId=self.sid,modelId=model))
                self.model = model
            else:
                raise ACPError("no ACP model selection available, specify default")
        res = await self.rpc("session/prompt",dict(sessionId=self.sid,prompt=prompt))
        if res["stopReason"]!="end_turn" or not self.chunks:
            raise ACPError("incomplete or empty turn")
        usage = res.get("usage") or {}
        content = "".join(self.chunks).strip()
        if content.startswith("```") and content.endswith("```"):
            content = re.sub(r"^```(?:json)?\s*","",content[:-3]).strip()
        return SimpleNamespace(model=self.model,usage=SimpleNamespace(
            prompt_tokens=usage.get("inputTokens"), completion_tokens=usage.get("outputTokens")),
            choices=[SimpleNamespace(finish_reason="stop",message=SimpleNamespace(content=content))])


class ACP:
    def __init__(self,cfg,name):
        self.cfg,self.name = cfg,name
        self.chat = SimpleNamespace(completions=self)

    async def request(self, model="default", messages=(), probe=None):
        args = command(self.cfg,self.name)
        timeout = self.cfg.get("acp",{}).get(self.name,{}).get("timeout",180)
        env = {k:v for k,v in os.environ.items() if not k.startswith("BOOK_AUDIT_")}
        if self.name=="codex":
            if proxy := os.getenv("BOOK_AUDIT_CODEX_PROXY"):
                env.update(HTTPS_PROXY=proxy,HTTP_PROXY=proxy,NO_PROXY="localhost,127.0.0.1")
            if path := os.getenv("BOOK_AUDIT_CODEX_PATH"):
                env["CODEX_PATH"] = path
            env.setdefault("CODEX_CONFIG",json.dumps({"sandbox_mode":"read-only","approval_policy":"never"}))
        for key in ("DEEPSEEK_API_KEY",self.cfg.get("key_env")):
            env.pop(key,None)
        with tempfile.TemporaryDirectory(prefix="book-acp-") as cwd:
            cwd = os.path.realpath(cwd)
            proc = await asyncio.create_subprocess_exec(*args,cwd=cwd,env=env,
                stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,start_new_session=True,limit=16*1024**2)
            try:
                return await asyncio.wait_for(Connection(proc).turn(cwd,model,blocks(messages),probe),timeout)
            finally:
                proc.stdin.close()
                try:
                    os.killpg(proc.pid,signal.SIGTERM)
                    await asyncio.wait_for(proc.wait(),2)
                except asyncio.TimeoutError:
                    os.killpg(proc.pid,signal.SIGKILL)
                    await proc.wait()
                except ProcessLookupError:
                    await proc.wait()

    def create(self, *, model, messages):
        return asyncio.run(self.request(model,messages))


def for_stage(client,cfg,stage):
    name = provider(cfg,stage)
    return client if name==OPENAI else ACP(cfg,name)


@contextmanager
def connect(cfg,key):
    if not needs_api(cfg):
        yield None
        return
    from openai import OpenAI
    with OpenAI(base_url=cfg["base_url"],api_key=key,max_retries=0,timeout=120) as client:
        yield client
