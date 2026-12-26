"""Live Codex-only image smoke test with one fixed local mathematical excerpt."""
from pathlib import Path
import json
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from book_pipeline.harness.providers import ACP
from book_pipeline.harness.visual import image_part

out = Path("runs/codex-acp-check")
out.mkdir(exist_ok=True)
image=Path("runs/books/verify-1216/p30d.png")
start=time.monotonic()
r=ACP({"acp":{"codex":{"timeout":180}}},"codex").create(model="default",messages=[
    {"role":"user","content":[{"type":"text","text":'Read the two displayed set identities. For each one, list the three large set operators left to right, using only ∩ and ∪. Return JSON {"first":"...","second":"..."}.'},image_part(image)]}])
data=json.loads(r.choices[0].message.content)
report=dict(source=str(image), model=r.model, result=data, seconds=round(time.monotonic()-start,2),
            usage=vars(r.usage),correct=data==dict(first="∩∪∩",second="∩∪∩"))
with (out/f"image-{time.time_ns()}.json").open("x") as f:
    print(json.dumps(report,ensure_ascii=False,indent=2),file=f)
print(json.dumps(report,ensure_ascii=False))
