"""Model inputs are isolated. Only the comparison and escalation see other readings."""
import base64
import json

from ..quality_audit import TEXT, VISION, COMPARE, ask

STRUCTURE = """只判断目标段落的结构。依据章节、相邻原始行、题号连续性和语气，
区分正文、例题、定义、课后习题和解答。检查跨页截断、公式误作题号及正文混入。
kind 表示目标实际类别，证据中指出分界和位置。上下文不属于目标。"""
JUDGE = """复核争议。依据视觉转录、上下文与各路证据，指出原串、可能的正确读法和出处。
无法定位时判 uncertain。额外返回 action，取值 keep、resegment、retranscribe、
expand_context 或 manual。仅建议，不改写原始材料。"""


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def request(stage, record, results, directory):
    candidate = {k: record[k] for k in ("expected", "number", "text")}
    if stage == "vision":
        images = []
        for image in record["images"]:
            data = base64.b64encode((directory / image["file"]).read_bytes()).decode()
            images.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})
        if not images:
            raise ValueError("No image")
        return VISION + "额外返回 transcription 字符串。", images
    if stage == "text":
        return TEXT, dumps(candidate)
    if stage == "comparison":
        return COMPARE, dumps({**candidate, "visual_reading": results["vision"]["transcription"]})
    context = {k: record[k] for k in ("chapter", "section", "context", "source_pages")}
    if stage == "structure":
        return STRUCTURE, dumps({**candidate, **context})
    if stage == "judge":
        return JUDGE, dumps({**candidate, **context, "flags": record["flags"], "checks": results})
    raise ValueError(stage)


def invoke(client, model, prompt, content, usage):
    def account(response):
        stats = getattr(response, "usage", None)
        usage.update(reported=response.model, input=getattr(stats, "prompt_tokens", None),
                     output=getattr(stats, "completion_tokens", None))

    data = ask(client, model, prompt, content, account)
    keys = ["kind", "verdict", "evidence", "requested_model", "reported_model"]
    if prompt.startswith(VISION):
        if not isinstance(data.get("transcription"), str) or not data["transcription"].strip():
            raise ValueError("Missing transcription")
        keys.append("transcription")
    if prompt.startswith(JUDGE):
        if data.get("action") not in ("keep", "resegment", "retranscribe", "expand_context", "manual"):
            raise ValueError("Missing judge action")
        keys.append("action")
    return {k: data[k] for k in keys}


def disputes(record, results):
    reasons = list(record["flags"])
    for stage in ("text", "structure", "vision", "comparison"):
        answer = results[stage]
        allowed = {record["expected"]}
        if stage == "vision":
            allowed.add("mixed")
            if "[?]" in answer["transcription"]:
                reasons.append("unreadable")
        if answer["verdict"] != "ok" or answer["kind"] not in allowed:
            reasons.append(stage)
    return reasons
