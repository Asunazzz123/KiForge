"""Read-only checks against the current export, independent of review flags."""
import argparse
import array
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .dataset import _is_problem_prompt, ngrams
from .harness.store import sha
from .manifest import BOOKS, source_path
from .quality_audit import collect, rows


def normalized(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())


def shingles(text):
    s = normalized(text)
    return {s[i:i+13] for i in range(len(s)-12)}


def matches(queries, references, threshold):
    # Invert only the query side to bound memory for multi-page body chunks.
    index = defaultdict(list)
    sizes = {}
    for key, text in queries.items():
        keys = shingles(text)
        sizes[key] = len(keys)
        for gram in keys:
            index[gram].append(key)
    found = []
    for ref, text in references.items():
        common = Counter(k for gram in shingles(text) for k in index.get(gram, ()))
        for key, n in common.items():
            if n / sizes[key] >= threshold:
                found.append(dict(query=key, reference=ref, shared=n, total=sizes[key],
                                  ratio=round(n/sizes[key], 4)))
    return sorted(found, key=lambda x: -x["ratio"])


def sequence(text):
    starts = re.findall(r"(?m)^[ \t]*(\d{1,3})[.、．](?!\d)[ \t]*(.{1,55})", text)
    runs = []
    for n, line in starts:
        if not runs or runs[-1][-1][0]+1 != int(n):
            runs.append([])
        runs[-1].append((int(n), line))
    return max(runs, key=len, default=[])


def inserted_numbers(problems, train, test):
    """Find a spurious numeric label between two consecutive exercises."""
    ordered = list(problems.values())
    result = []
    for prev, mid, nxt in zip(ordered, ordered[1:], ordered[2:]):
        if not (prev["book"] == mid["book"] == nxt["book"]
                and prev["source_pages"][-1] == mid["source_pages"][0]):
            continue
        if not all(x["number"].isdecimal() for x in (prev, mid, nxt)):
            continue
        a, b, c = (int(x["number"]) for x in (prev, mid, nxt))
        if c != a+1 or b in (a,c):
            continue
        pair = [prev["id"], mid["id"]]
        result.append(dict(ids=pair, numbers=[a,b,c], page=mid["source_pages"][0],
                           cross_split=any(k in train for k in pair) and any(k in test for k in pair),
                           tail=prev["prompt_latex"][-100:], head=mid["prompt_latex"][:100]))
    return result


def verify_partition(train, test):
    """A different string or ID is insufficient when a source was split in half."""
    def tags(group):
        return {(field, r[field]) for r in group.values() for field in ("split_group","family_id") if field in r} | {
            ("source", prior) for r in group.values() for prior in r.get("prior_ids", [])}
    return sorted(tags(train) & tags(test))


def packing_matches(directory, stem, records):
    meta = json.loads((directory / f"{stem}.json").read_text())
    ids = array.array("H")
    for r in records:
        ids.extend(list(r["text_latex"].encode("utf8")))
        ids.append(256)
    length = len(ids)
    ids.extend([256]*(-length % 2048))
    if sys.byteorder != "little":
        ids.byteswap()
    return (ids.tobytes() == (directory / f"{stem}.bin").read_bytes()
            and length == meta["tokens_before_padding"]
            and meta["documents"] == len(records) and meta["eos_id"] == 256
            and meta["byte_order"] == "little" and meta["dtype"] == "uint16"
            and meta["padding_tokens"] == len(ids)-length
            and meta["sequence_length"] == 2048 and len(ids) == meta["sequences"]*2048)


def verify(root, out):
    import fitz
    ds = root / "dataset"
    out.mkdir(exist_ok=False, parents=True)

    def save(name, value):
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf8")

    manifest = json.loads((ds / "manifest.json").read_text())
    failed = [k for k, v in manifest.items()
              if not (ds/k).is_file() or sha(ds/k) != v["sha256"] or (ds/k).stat().st_size != v["bytes"]]
    sources = {}
    for book in BOOKS:
        path = source_path(book)
        with fitz.open(path) as pdf:
            sources[book["slug"]] = (path.name, sha(path), len(pdf))
    tables = {}
    for name in ["pretrain_corpus", "rl/problems_all", "rl/train", "rl/test"]:
        data = list(rows(ds / (name + ".jsonl")))
        tables[name] = {r["id"]:r for r in data}
        if len(tables[name]) != len(data):
            raise ValueError(f"Duplicate IDs in {name}")
    body, problems, train, test = tables.values()
    invalid = []
    for r in [*body.values(), *problems.values()]:
        name, digest, count = sources[r["book"]]
        if (name != r["source_file"] or digest != r["source_sha256"] or not r["source_pages"]
                or not all(1 <= p <= count for p in r["source_pages"])):
            invalid.append(r["id"])
    packed = packing_matches(ds, "pretrain", body.values())
    visual_packed = None
    if "visual_corpus.jsonl" in manifest:
        visual = list(rows(ds/"visual_corpus.jsonl"))
        visual_packed = (visual == [r for r in body.values() if r["source_verified"]]
                         and packing_matches(ds, "visual", visual))
    omitted = {}
    for key in problems.keys() - train.keys() - test.keys():
        g = ngrams(problems[key]["prompt_latex"])
        if g:
            score, ref = max((len(g & ngrams(r["prompt_latex"]))/len(g), k) for k,r in train.items())
            omitted[key] = dict(ratio=score, train=ref)
        else:
            omitted[key] = None
    missing, by_book, sequences = [], {}, []
    records = collect(root)
    for book in sources:
        group = [r for r in records if r["book"] == book]
        for item in rows(root/"latex"/(book+".problems.jsonl")):
            if item["id"] not in problems:
                t = item["prompt_latex"].strip()
                reason = "short" if len(t)<20 else "prompt_filter" if not _is_problem_prompt(t) else "other"
                missing.append(dict(id=item["id"], pages=item["source_pages"], reason=reason, text=t))
        by_book[book] = {kind:{"total":len(sub), "flags":sum(bool(r["flags"]) for r in sub),
                               "no_exported_page":sorted(set(range(1,sources[book][2]+1))-
                                                         {p for r in sub for p in r["source_pages"]})}
                         for kind in ("body","problem") if (sub:=[r for r in group if r["expected"] == kind])}
    for key, r in body.items():
        run = sequence(r["text_latex"])
        if len(run) >= 3:
            sequences.append(dict(id=key, pages=r["source_pages"], run=run,
                                  cues=len(re.findall(r"证明|试问|试求|试作|求证|\b(?:prove|show|find|compute)\b",
                                                      r["text_latex"],re.I))))
    sequences.sort(key=lambda s:-len(s["run"]))
    queries = {k:v["prompt_latex"] for k,v in problems.items()}
    overlaps = matches(queries, {k:v["text_latex"] for k,v in body.items()}, .5)
    leaks = matches({k:queries[k] for k in test}, {k:queries[k] for k in train}, .65)
    save("by_book.json", by_book)
    save("missing.json", missing)
    save("sequences.json", sequences)
    pairs = inserted_numbers(problems, train, test)
    save("boundaries.json", pairs)
    save("overlaps.json", dict(body=overlaps, test=leaks))
    save("flags.json", [{k:r[k] for k in ("id","source_pages","expected","flags")} for r in records if r["flags"]])
    pending_path = root / "review" / "pending.jsonl"
    pending_ids = {r["id"] for r in rows(pending_path)} if pending_path.exists() else set()
    report = dict(manifest_files=len(manifest), manifest_errors=failed, invalid_source=invalid, packed=packed,
                  visual_packed=visual_packed,
                  shared_source_groups=verify_partition(train,test),
                  pending_in_export=sorted(pending_ids.intersection(problems)),
                  sources=len(sources), counts={k:len(t) for k,t in tables.items()},
                  split_intersection=sorted(train.keys() & test.keys()), omitted=omitted,
                  split_errors=[k for label, group in (("train",train),("test",test)) for k,v in group.items()
                                if problems.get(k)!=v or v["split"]!=label],
                  pretrain_matches=len(overlaps), test_matches=len(leaks),
                  inserted_numbers=len(pairs), cross_split=sum(p["cross_split"] for p in pairs),
                  dropped_candidates=Counter(r["reason"] for r in missing),
                  number_runs=len(sequences), runs_with_cues=sum(r["cues"]>=2 for r in sequences),
                  flags=Counter(r["expected"] for r in records if r["flags"]))
    save("summary.json", report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/books"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.root, args.out)
