"""Rebuild a local edition-bound corpus without modifying the previous run."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path

from .dataset import pack_records, write_jsonl
from .editions import LAYOUT, region
from .harness.store import sha
from .manifest import BOOKS, source_path
from .pdf_sources import convert_ocr, extract_text_pdf
from .quality_audit import rows, signals
from .stein_repair import repair
from .verify_export import matches, normalized, sequence

HERE = Path(__file__).parent
# Reserve entire works. Keep Rudin's English and translated Principles together.
HOLDOUT = {"stein_fourier", "liao_fufenxi", "zhang_bianfen"}
NUMBER = re.compile(r"^(\d{1,3})[\.．、。](?!\d)\s*(\S.*)")
SECTION = re.compile(r"^(?:[§S$]\s*\d+\.\d+|第.{1,5}[章节讲]|注\s*记$|参考文献)")
SUSPECT = {
    ("cheng_shifenxi", 163, "23"): "needs_prior_result",
    ("cheng_shifenxi", 163, "24"): "definition_in_source",
    ("cheng_shifenxi", 164, "29"): "normalization_in_source",
    ("liao_fufenxi", 108, "6"): "coordinate_misprint",
    ("rudin_shuxuefenxi", 43, "15"): "requires_theorem",
    ("rudin_shuxuefenxi", 44, "28"): "source_claim_requires_math_review",
    ("rudin_principles_retyped", 33, "1.19"): "missing_distinctness_assumption",
    ("zhang_bianfen", 101, "4"): "unspecified_integrability",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def uid(slug, kind, *items):
    payload = json.dumps(items, ensure_ascii=False).encode()
    return slug + "-" + kind + hashlib.sha256(payload).hexdigest()[:16]


def problem_family(record):
    """Only link known equivalents, never infer identities from labels alone."""
    page = record["source_pages"][0]
    slug, n = record["book"], record["number"]
    if slug == "rudin_principles_retyped" and page in (32,33) and n.startswith("1."):
        return "rudin-principles-" + n
    if slug == "rudin_shuxuefenxi" and page in (23,24,25):
        return "rudin-principles-1." + n
    if slug == "liao_fufenxi" and page == 109 and n in ("10","21"):
        return "liao-5-hurwitz"
    return record["id"]


def ingest(book, prior, root, digest, page_count, reuse):
    """Re-extract layout and keep original OCR boxes for the image-only books."""
    slug = book["slug"]
    filename = slug + ".jsonl"
    dest = root / "raw" / filename
    if book["strategy"] == "ocr":
        boxes = prior / "ocr" / filename
        shutil.copyfile(boxes, root / "ocr" / filename)
        convert_ocr(book, root / "ocr" / filename, dest)
    elif not reuse:
        extract_text_pdf(book, dest)
    raw = list(rows(dest))
    if ([r["pdf_page"] for r in raw] != list(range(1, page_count+1))
            or any(r["book"] != slug for r in raw)):
        raise ValueError(f"{slug}: invalid source pages")
    backup = list(rows(prior / "review" / "backup" / filename))
    reviewed = list(rows(prior / "pages" / filename))
    if len(backup) != page_count or len(reviewed) != page_count:
        raise ValueError(f"{slug}: incomplete prior review")
    for r, old, checked in zip(raw, backup, reviewed):
        if any(x["book"] != slug or x["pdf_page"] != r["pdf_page"] for x in (old,checked)):
            raise ValueError(f"{slug}: invalid prior review position")
        # Reapply a reviewed page only when the underlying character stream agrees.
        if re.sub(r"\s+", "", r["text"]) == re.sub(r"\s+", "", old["text"]) and old["text"] != checked["text"]:
            r.update(text=checked["text"], prior_edit=True)
        r.update(source_sha256=digest, region=region(slug, r["pdf_page"])[1])
    write_jsonl(root / "pages" / filename, raw)
    return raw


def recover(slug, pages):
    """Find previously missed items inside mapped exercise sections. Review only."""
    active = None
    for page in pages:
        p = page["pdf_page"]
        chapter, role = region(slug, p)
        if role not in ("exercise", "mixed"):
            active = None
            continue
        lines = [x.strip() for x in page["text"].splitlines() if x.strip()]
        for i, line in enumerate(lines):
            if i == 0 and re.search(r"章|讲|注记|习题|复分析基础|^\D{1,28}\s*\d+$|^[•・]?\s*\d+\s+[A-Z ]{5,}$", line):
                continue
            if SECTION.match(line) or re.match(r"^(?:习\s*题|Exercises$|EXERCISES$)",line):
                active = None
                continue
            match = NUMBER.match(line)
            if slug == "rudin_real_complex":
                match = re.match(r"^([1-9]\d?)\s+([A-Z].+)", line)
            elif slug == "rudin_principles_retyped":
                match = re.match(r"^(\d+\.\d+)\.\s*(.+)", line)
            if match:
                n, text = match.groups()
                active = dict(number=n, chapter=chapter, section="Exercises" if slug.startswith("rudin_")
                              and slug.endswith(("retyped","complex")) else "习题",
                              source_pages=[p], prompt_latex=text, origin="numbered_region")
                yield active
            elif active is not None:
                active["prompt_latex"] += "\n"+line
                if p != active["source_pages"][-1]:
                    active["source_pages"].append(p)


def checked_data(book):
    path = HERE / "verified" / (book["slug"]+".json")
    if book["slug"].startswith("stein_"):
        return {"problems":[], "body":[]}
    return load(path)


def questions(book, pages, prior, common, checked):
    slug = book["slug"]
    old = list(rows(prior / "latex" / (slug+".problems.jsonl")))
    original = repair(book, old)
    checked_rows = checked["problems"] + [r for r in original if r.get("source_verified")]
    review, keep, replaced = [], [], []
    keys = set()
    observed = {}
    for r in old:
        observed.setdefault((r["source_pages"][0],r["number"]), []).append(r["id"])
    for r in checked_rows:
        p, n, text = r["source_pages"][0], r["number"], r["prompt_latex"].strip()
        chapter, role = region(slug, p)
        section = r["section"]
        if slug.startswith("stein_"):
            section = "Exercises / Problems"
        k = (p, section, n)
        if k in keys or role == "outside" or not text or text.count("$")%2:
            raise ValueError(f"{slug}: invalid checked item {k}")
        keys.add(k)
        reasons = list(r.get("review_reasons", []))
        if reason := SUSPECT.get((slug,p,n)):
            reasons.append(reason)
        if re.search(r"\bprevious (?:exercises?|problems?)\b|按习题|上题|由习题|参看习题", text, re.I):
            reasons.append("context_required")
        sources = r.get("merged_ids") or observed.get((p,n), [])
        if slug=="zhou_shibian" and p==72 and n=="1" and len(sources)==2:
            sources = sources[:1] if "思考题" in section else sources[1:]
        # Bracketed English hints can give away a construction. Keep them in
        # the private transcription, never in a held-out prompt.
        text, hint, _ = text.partition("[Hint:")
        item = dict(common, id=uid(slug,"p",*k), chapter=chapter, section=section, number=n,
                    prompt_latex=text.strip(), source_pages=r["source_pages"], origin="pdf_visual",
                    context_pages=r.get("context_pages", []), hint_removed=bool(hint),
                    contains_hint=bool(re.search(r"提示|设法|Hint:",text)),
                    source_verified=True, prior_ids=sources, review_reasons=reasons,
                    answer_included=False, reward_type="unverified_math",
                    excluded_from_pretraining=True, needs_review=bool(reasons))
        if reasons:
            review.append(item)
        else:
            keep.append(item)

    anchored = {(p,r["number"]) for r in checked_rows for p in r["source_pages"]}
    # Replace entire confirmed spans so a wrong OCR label cannot survive as a second task.
    full_pages = {p for r in checked_rows for p in r["source_pages"]} if not slug.startswith("stein_") else set()
    seen = set()
    for r in original + ([] if slug.startswith("stein_") else list(recover(slug, pages))):
        p, n = r["source_pages"][0], r["number"]
        if (p,n) in anchored or r.get("source_verified"):
            continue
        text = r["prompt_latex"].strip()
        if p in full_pages and (slug,p,n) != ("liao_fufenxi",109,"20"):
            replaced.append(dict(book=slug, source_pages=r["source_pages"], number=n,
                                 id=r.get("id"), reason="check_against_visual_span", prompt_latex=text))
            continue
        if (p,n) in seen:
            continue
        seen.add((p,n))
        reasons = ["unverified_ocr" if book["strategy"]=="ocr" else "unverified_text_layer"]
        reasons.extend(r.get("review_reasons", []))
        if not text or len(text)<20 or re.search(r"(?:试证明|试证|[=,+]|that|whenever)\s*$",text):
            reasons.append("possibly_truncated")
        if region(slug,p)[1] == "mixed":
            reasons.append("mixed_section")
        if (slug,p,n) == ("liao_fufenxi",109,"20"):
            reasons.append("ambiguous_integration_path")
        review.append(dict(common, id=uid(slug,"q",p,n), source_pages=r["source_pages"],
                           chapter=region(slug,p)[0], section=r["section"], number=n, prompt_latex=text,
                           prior_ids=r.get("merged_ids",[r["id"]] if "id" in r else []),
                           origin=r.get("origin","prior_candidate"), needs_review=True,
                           review_reasons=reasons + list(signals(r)), source_verified=False))
    return keep, review, replaced


def narrative(text):
    """High precision prose-only path. Never stitch across a dropped formula."""
    text = unicodedata.normalize("NFC", text).translate(str.maketrans(
        {"ﬀ":"ff","ﬁ":"fi","ﬂ":"fl","ﬃ":"ffi","ﬄ":"ffl","’":"'","‘":"'","“":'"',"”":'"'}))
    text = re.sub(r"\b(one|two|three|finite|infinite|higher|lower|non)-\s*\n", r"\1-", text)
    text = re.sub(r"(?<=[a-z])-\s*\n(?=[a-z])", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not (85 <= len(text) <= 3900 and re.match(r"[A-Z][a-z]",text)
            and text.endswith((".", '."',".)"))):
        return None
    if re.search(r"[^a-zA-ZÀ-ÿ0-9,.;:'\"!?()\s–—-]|[a-z][A-Z]|[A-Za-z]\d|\d[A-Za-z]|\b[A-Z]{2,}\b",text):
        return None
    if re.search(r"\b(?:exercises?|problems?\s+\d|solution|hint|figure|proof|index|chapter\s+\d+|"
                 r"subscript|superscript|proposition|theorem\s+\d+|show that|prove that|left to the reader)\b",text,re.I):
        return None
    if (text.count("(")!=text.count(")") or len(re.findall(r"\b[a-zA-Z]{2,}\b", text)) < 14
            or re.search(r"\b[b-hj-rt-zB-HJ-Z]\b|\b\w{21,}\b",text)):
        return None
    return text


def excerpts(raw):
    """Keep complete blocks first, then individual clean sentences surrounded by punctuation."""
    whole = narrative(raw)
    if whole:
        yield whole
        return
    for part in re.split(r"(?<=[.!?])\s+(?=[A-Z][a-z])",raw):
        sentence = narrative(part)
        if sentence and not re.match(r"(?:This|Thus|Hence|Then|It|We now|In fact|Here|These)\b",sentence):
            yield sentence


def body_blocks(book, doc, pages, common, checked, reserved, rejected):
    slug = book["slug"]
    manual = set()
    for block in checked["body"]:
        manual.update(block["source_pages"])
        yield dict(common, **block, source_type="pdf_visual", source_verified=True,
                   chapter=region(slug,block["source_pages"][0])[0])
    for r in pages:
        p = r["pdf_page"]
        if p in manual:
            continue
        reason = ""
        if r["region"] != "body":
            reason = r["region"]
        elif p in reserved or re.search(r"思考题|习\s*题|(?im:^\s*(?:\d+\s*)?(?:exercises|problems)\b)", r["text"]):
            reason = "candidate_page"
        elif book["strategy"] == "ocr":
            reason = "ocr_needs_review"
        elif slug == "rudin_real_complex":
            reason = "unreliable_glyphs"
        if reason:
            rejected.append(dict(book=slug,page=p,reason=reason))
            continue
        count = 0
        for block in doc[p-1].get_text("blocks"):
            if block[6] != 0:
                continue
            for text in excerpts(block[4]):
                count += 1
                yield dict(common, text_latex=text, chapter=region(slug,p)[0], section="",
                           source_pages=[p], source_type="pdf_text_layer", source_verified=False,
                           bbox=list(block[:4]))
        if not count:
            rejected.append(dict(book=slug,page=p,reason="no_complete_prose_block"))


def split_questions(candidates, review):
    groups = {}
    keep = []
    for r in candidates:
        group = "rudin_principles" if r["book"] in (
            "rudin_principles_retyped", "rudin_shuxuefenxi") else r["book"]
        split = "test" if r["book"] in HOLDOUT else "train"
        if groups.setdefault(group, split) != split:
            raise ValueError("Conflicting translation assignments")
        keep.append(dict(r, split=split, split_group=group, family_id=problem_family(r)))
    train = {r["id"]:r["prompt_latex"] for r in keep if r["split"] == "train"}
    test = {r["id"]:r["prompt_latex"] for r in keep if r["split"] == "test"}
    bad = {m["query"] for m in matches(test,train,.65)}
    bad.update(m["reference"] for m in matches(train,test,.65))
    seen = set()
    result = []
    for r in keep:
        text = normalized(r["prompt_latex"])
        if r["id"] in bad or text in seen:
            review.append(dict(r,needs_review=True, review_reasons=["duplicate_or_overlap"]))
            continue
        seen.add(text)
        result.append(r)
    return result


def pending_body(book, pages, common, blocks, reserved):
    """One re-readable candidate per body page, never pack raw OCR as accepted text."""
    manual = {p for b in blocks if b["source_verified"] for p in b["source_pages"]}
    slug = book["slug"]
    for r in pages:
        p = r["pdf_page"]
        if r["region"] != "body" or p in manual or p in reserved or not r["text"].strip():
            continue
        reasons = ["check_layout"] if book["strategy"] == "text" else ["check_ocr"]
        if len(sequence(r["text"])) >= 3 or re.search("习题|思考题|Exercises|Problems", r["text"]):
            reasons.append("check_exercise_boundary")
        yield dict(common, id=uid(slug,"page",p), source_pages=[p], chapter=region(slug,p)[0],
                   section="", text_latex=r["text"], needs_review=True, review_reasons=reasons,
                   excluded_from_pretraining=True, origin="page_for_resegmentation")


def export(out, body, problems, review, rejected, replaced, inventory):
    ds = out / "dataset"
    questions_out = split_questions(problems, review)
    by_id = {}
    seen = set()
    for r in body:
        text = r["text_latex"]
        key = normalized(text)
        if key in seen:
            continue
        seen.add(key)
        k = uid(r["book"], "b", r["source_pages"], text)
        by_id[k] = dict(r, id=k, needs_review=not r["source_verified"], excluded_from_pretraining=False)
    # Check against pending questions too. A missed exercise must not be made safe
    # just by dropping it from the prompt export.
    all_queries = {r["id"]:r["prompt_latex"] for r in questions_out + review}
    hits = matches(all_queries, {k:r["text_latex"] for k,r in by_id.items()}, .5)
    for h in hits:
        by_id.pop(h["reference"],None)
    corpus = list(by_id.values())
    if not corpus or not questions_out:
        raise ValueError("Empty export")
    train = [r for r in questions_out if r["split"] == "train"]
    test = [r for r in questions_out if r["split"] == "test"]
    if not train or not test or len({r["id"] for r in questions_out}) != len(questions_out):
        raise ValueError("Invalid problem partition")
    write_jsonl(ds / "pretrain_corpus.jsonl", corpus)
    verified = [r for r in corpus if r["source_verified"]]
    write_jsonl(ds / "visual_corpus.jsonl", verified)
    pack_records(verified, ds / "visual.bin")
    packing = pack_records(corpus, ds / "pretrain.bin")
    for name, data in (("problems_all",questions_out),("train",train),("test",test)):
        write_jsonl(ds / "rl" / (name+".jsonl"), data)
    for b in BOOKS:
        slug = b["slug"]
        write_jsonl(out/"latex"/(slug+".problems.jsonl"),[r for r in questions_out if r["book"] == slug])
    for name, records in (("pending",review),("excluded_pages",rejected),("displaced",replaced),
                          ("pretrain_overlap",hits)):
        write_jsonl(out / "review" / (name+".jsonl"), records)
    stats = {}
    for slug in LAYOUT:
        stats[slug] = {label:sum(r["book"] == slug for r in group) for label,group in (
            ("body",corpus), ("train",train), ("test",test), ("pending",review))}
    report = dict(books=stats, pdf_pages=sum(b["pages"] for b in inventory), body=len(corpus),
                  body_characters=sum(len(r["text_latex"]) for r in corpus),
                  families=len({r["family_id"] for r in questions_out}),
                  visual_body=sum(r["source_verified"] for r in corpus),
                  problems=len(questions_out),train=len(train),test=len(test),pending=len(review),
                  visual_prompts_reviewed=sum(r.get("source_verified",False) for r in questions_out+review),
                  body_review_pages=sum(1 for _ in rows(out/"review"/"body.jsonl")),
                  pending_reasons=Counter(reason for r in review for reason in r["review_reasons"]),
                  excluded_pages=Counter(r["reason"] for r in rejected),displaced=len(replaced),packing=packing)
    save(ds / "report.json",report)
    lines = ["# 书籍清洗与题库重建", "",
             f"原书共 {report['pdf_pages']} 页。正文 {len(corpus)} 条，"
             f"其中原图转录 {report['visual_body']} 条。其余为文字层筛选片段，保留复核标记。",
             f"题干共 {len(questions_out)} 条，按整书分为训练 {len(train)}、测试 {len(test)}。"
             f"按已知译本和同题关系归入 {report['families']} 组。没有配套答案或自动判分器。",
             f"另有 {len(review)} 条候选供复核，未计入题目集。仅原页核对版正文见 visual_corpus.jsonl。", "",
             "| 图书 | 正文 | 训练题 | 测试题 | 待核候选 |", "|---|---:|---:|---:|---:|"]
    for b in BOOKS:
        t = stats[b["slug"]]
        lines.append(f"| {b['title']} | {t['body']} | {t['train']} | {t['test']} | {t['pending']} |")
    lines += ["", "题目以原图为依据，统一公式写法，部分题干补入本节定义或移去提示。"
              "题干核对不保证数学命题正确。有争议的记录和未核的 OCR 不进当前题库。",
              "同一本书的讲解可能进入预训练正文。测试集只隔离题目，不模拟整本书从未见过的场景。",
              "此目录只供本地研究，保留原始来源与许可状态。"]
    (ds/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    save(ds / "manifest.json",{str(p.relative_to(ds)):dict(sha256=sha(p),bytes=p.stat().st_size)
                               for p in sorted(ds.rglob("*")) if p.is_file() and p.name!="manifest.json"})
    return report


def rebuild(prior, out, cache=None):
    import fitz
    editions = load(HERE / "editions.json")
    sources = {r["file"]:r["sha256"] for r in load(prior/"inventory.json")}
    out.mkdir(parents=True,exist_ok=False)
    for name in ("pages","raw","ocr","review","dataset/rl","latex"):
        (out/name).mkdir(parents=True)
    inventory, questions_out, pending, displaced, body, rejected, page_queue = [], [], [], [], [], [], []
    box_hashes = load(HERE / "vision_cache.json")
    for b in BOOKS:
        slug = b["slug"]
        path = source_path(b)
        digest = sha(path)
        if digest != editions[path.name] or digest != sources[path.name]:
            raise ValueError(f"Unrecognized edition {slug}")
        if b["strategy"] == "ocr" and sha(prior/"ocr"/(slug+".jsonl")) != box_hashes[slug]:
            raise ValueError(f"{slug}: unexpected OCR cache, check the edition and page alignment")
        raw_path = out/"raw"/(slug+".jsonl")
        if cache and b["strategy"]=="text":
            old = cache / "raw" / raw_path.name
            manifest = load(cache / "inputs.json")
            if sha(old)!=manifest[slug]["raw_sha256"] or manifest[slug]["sha256"]!=digest:
                raise ValueError(f"{slug}: invalid page cache")
            shutil.copyfile(old,raw_path)
        common = dict(book=slug,language=b["language"],title=b["title"],source_file=path.name,
                      source_sha256=digest,license_status="copyrighted_user_local")
        with fitz.open(path) as doc:
            pages = ingest(b,prior,out,digest,len(doc),bool(cache))
            inventory.append(dict(file=path.name,sha256=digest,slug=slug,pages=len(doc),
                                  bytes=path.stat().st_size,raw_sha256=sha(raw_path),
                                  prior_candidates_sha256=sha(prior/"latex"/(slug+".problems.jsonl")),
                                  checked_sha256=sha(HERE/"stein_checked.json" if slug.startswith("stein_")
                                                     else HERE/"verified"/(slug+".json")),
                                  boxes_sha256=sha(out/"ocr"/(slug+".jsonl")) if b["strategy"]=="ocr" else None,
                                  prior_pages_reused=sum(bool(r.get("prior_edit")) for r in pages),
                                  strategy="pypdf_layout" if b["strategy"]=="text" else "vision_boxes_regrouped"))
            checked = checked_data(b)
            kept, todo, replaced = questions(b,pages,prior,common,checked)
            for r in kept + todo + checked["body"]:
                if not r["source_pages"] or not all(1<=p<=len(doc) for p in r["source_pages"] + r.get("context_pages",[])):
                    raise ValueError(f"{slug}: invalid page")
            questions_out.extend(kept)
            pending.extend(todo)
            displaced.extend(replaced)
            reserved = {p for r in kept + todo + replaced for p in r["source_pages"]}
            blocks = list(body_blocks(b,doc,pages,common,checked,reserved,rejected))
            body.extend(blocks)
            page_queue.extend(pending_body(b,pages,common,blocks,reserved))
            print(slug,len(doc),len(kept),len(todo),flush=True)
    write_jsonl(out / "review" / "body.jsonl", page_queue)
    save(out / "inventory.json",inventory)
    save(out / "inputs.json",{r["slug"]:r for r in inventory})
    result = export(out,body,questions_out,pending,rejected,displaced,inventory)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    from .verify_export import verify
    checks = verify(out, out / "audit")
    if not checks["packed"] or not checks["visual_packed"] or any(checks[k] for k in (
        "manifest_errors", "invalid_source", "split_intersection", "split_errors", "omitted",
        "shared_source_groups", "pending_in_export", "pretrain_matches", "test_matches", "cross_split"
    )):
        raise ValueError("Export failed the integrity checks. See audit/summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior",type=Path,default=Path("runs/books"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--cache",type=Path,help="Reuse text extraction from a previous checked rebuild")
    args = parser.parse_args()
    rebuild(args.prior,args.out,args.cache)
