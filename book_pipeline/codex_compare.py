"""Repeat only the visual arm using the exact frozen Step inputs via Codex ACP."""
import argparse
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .harness.providers import ACP
from .harness.visual import image_part
from .harness.store import sha
from .step_compare import REF, save

def run(out):
    base = Path("runs/step5-paired")
    plan = json.loads((base/"plan.json").read_text())
    assert sha(REF)==plan["ref_sha256"]
    out.mkdir(parents=True,exist_ok=True)
    def one(job):
        i=job["i"]
        dest=out/f"{i}.json"
        if dest.exists():
            return
        paths=[base/f"{i}-{n}.png" for n in job["pages"]]
        content=[{"type":"text","text":"目标题号 "+",".join(map(str,job["nums"]))}]
        content.extend(image_part(p) for p in paths)
        start=time.monotonic()
        try:
            result=ACP({"acp":{"codex":{"timeout":180}}},"codex").create(
                model="default",messages=[dict(role="system",content=plan["prompt"]),
                                          dict(role="user",content=content)])
            record=dict(i=i,model=result.model,seconds=round(time.monotonic()-start,2),
                        usage=vars(result.usage),content=result.choices[0].message.content,
                        images={p.name:sha(p) for p in paths},plan_sha256=sha(base/"plan.json"))
            save(dest,record)
            print(i,result.model,record["usage"],flush=True)
        except Exception as e:
            print(i,type(e).__name__,str(e)[:100],flush=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one,plan["cases"]))
    assert sha(REF)==plan["ref_sha256"]
    return int(any(not (out/f"{j['i']}.json").exists() for j in plan["cases"]))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    raise SystemExit(run(parser.parse_args().out))
