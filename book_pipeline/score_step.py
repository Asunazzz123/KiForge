"""Rescore saved responses without any network requests or changes to the benchmark."""
import argparse
import json
import re
import unicodedata
from collections import Counter

from .step_compare import Path, REF, ROOT, sha, rows, save


def norm(s):
    s=unicodedata.normalize("NFKC",s)
    s=re.sub(r"\\(?:left|right|qquad|quad|displaystyle)\b|\\[,;!]|[\s$]","",s)
    for src,dst in [(r"\leqslant",r"\le"),(r"\geqslant",r"\ge"),(r"\ldots",r"\cdots"),
                    (r"\leq",r"\le"),(r"\geq",r"\ge"),(r"\neq",r"\ne")]:
        s=s.replace(src,dst)
    return s


def edits(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):
            cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]


def parse(r):
    if r["finish"]!="stop":
        return {}
    raw=re.sub(r"^```(?:json)?|```$","",(r["content"] or "").strip())
    try:
        data=json.loads(raw)
    except ValueError:
        # Preserve the commands in math regions of an otherwise invalid JSON
        # string (including \ne and \beta which start with valid JSON escapes).
        raw=re.sub(r"\$[^$]*\$",lambda m:re.sub(r"(?<!\\)\\(?!\\)",lambda _:"\\\\",m[0]),raw)
        data=json.loads(raw)
    return data if isinstance(data,dict) else {}


def score(out):
    plan=json.loads((out/"plan.json").read_text())
    assert sha(REF)==plan["ref_sha256"]
    ref={r["id"]:r for r in rows(REF)}
    legacy={r["id"]:r for r in rows(ROOT/"dataset/rl/problems_all.jsonl")}
    grades=json.loads((out/"grades.json").read_text())
    details=[]
    totals={m:Counter() for m in ("image","ocr","legacy")}
    first={m:Counter() for m in ("image","ocr")}
    for job in plan["cases"]:
        i=job["i"]
        outputs={}
        for m in ("image","ocr"):
            for suffix in ("","-retry"):
                r=json.loads((out/f"{i}-{m}{suffix}.json").read_text())
                assert r["requested"]==r["reported"]=="step-5"
                outputs[m]=parse(r)
                if r["finish"]=="stop":
                    try:
                        json.loads(r["content"])
                    except ValueError:
                        totals[m]["format_repaired"]+=len(job["nums"])
                u=r["usage"]
                assert u["prompt_tokens"]+u["completion_tokens"]==u["total_tokens"]
                cost=dict(requests=1,prompt=u["prompt_tokens"],completion=u["completion_tokens"],
                          total=u["total_tokens"],reasoning=u["completion_tokens_details"]["reasoning_tokens"],
                          truncated=int(r["finish"]=="length"))
                totals[m].update(cost)
                if not suffix:
                    first[m].update(cost)
                    first[m]["covered"]+=len(outputs[m])
                    first[m]["correct"]+=sum(bool(outputs[m].get(str(n))) and f"{i}-{n}" not in grades[m]
                                              for n in job["nums"])
                if r["finish"]!="length":
                    break
        for id in job["ids"]:
            row=ref[id]
            n=row["number"]
            gold=row["prompt_latex"]
            old=[legacy[k] for k in row["prior_ids"] if k in legacy]
            assert len(old)<=1
            item=dict(id=id,i=i,number=n,reference=gold,book=job["book"],pages=row["source_pages"])
            for m in totals:
                text=(old[0]["prompt_latex"] if old else "") if m=="legacy" else outputs[m].get(n,"")
                reason=grades[m].get(f"{i}-{n}","") if text else "无可用记录"
                a,b=norm(gold),norm(text)
                dist=edits(a,b)
                item[m]=dict(text=text,reason=reason,correct=not reason,edits=dist)
                totals[m].update(samples=1,covered=int(bool(text)),correct=int(not reason),edits=dist,chars=len(a))
            details.append(item)
    summary={}
    for m,t in totals.items():
        summary[m]=dict(t,accuracy=t["correct"]/t["samples"],cer=t["edits"]/t["chars"],
                        per_problem=t["total"]/t["samples"] if m!="legacy" else None,
                        per_correct=t["total"]/t["correct"] if m!="legacy" and t["correct"] else None)
    summary["pairs"]=Counter(f"image={d['image']['correct']},ocr={d['ocr']['correct']}" for d in details)
    summary["first"]=first
    save(out/"comparison.json",details)
    save(out/"summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    score(p.parse_args().out)
