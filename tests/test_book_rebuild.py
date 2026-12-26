import json

from book_pipeline.dataset import _is_problem_prompt, write_jsonl
from book_pipeline.editions import region
from book_pipeline.quality_audit import collect
from book_pipeline.rebuild import excerpts, recover, split_questions
from book_pipeline.stein_repair import _restore
from book_pipeline.structure import parse_book
from book_pipeline.verify_export import verify_partition


def test_formula_does_not_become_problem(tmp_path):
    path = tmp_path / "pages.jsonl"
    write_jsonl(path, [dict(pdf_page=44,source="macos_vision_ocr",
        text="第一章 集合与点集\n习题\n14. 证明全体超越数的基数是 c.\n"
             "S1.4 R”中点与点之间的距离•点集的极限点\n2十y=（5十か）；\n定义1.16 设x")])
    book = parse_book({"slug":"demo"},path)
    assert [p.number for p in book.problems] == ["14"]
    assert "定义" not in book.problems[0].prompt
    assert any("定义" in block.text for block in book.body_blocks)
    assert _is_problem_prompt("试问：直线上所有开区间的全体形成的集合的基数是什么？")
    assert not _is_problem_prompt("十y=（5十か）；\n定义1.16 设x")


def test_unseen_exercise_pages_and_answer_appendix():
    assert region("zhou_shibian",75)[1] == "exercise"
    assert region("zhou_shibian",326)[1] == "outside"
    assert region("cheng_shifenxi",164)[1] == "mixed"
    assert region("liao_fufenxi",109)[1] == "exercise"
    assert region("rudin_shuxuefenxi",43)[1] == "exercise"
    assert region("rudin_real_complex",397)[1] == "exercise"
    pages = [{"pdf_page":74,"text":"22. 试证明下式"},
             {"pdf_page":75,"text":"续上一页\n23. 请计算\n24.求证"}]
    records = list(recover("zhou_shibian",pages))
    assert records[0]["source_pages"] == [74,75]
    assert [r["number"] for r in records] == ["22","23","24"]


def test_layout_label_outranks_number_like_fragment():
    records = [dict(id=n,source_pages=[180],number=n,prompt_latex="part " + n) for n in ("9","14","10")]
    merged = _restore("stein_fourier", records, [(180,"9"),(180,"10")], {})
    assert merged[0]["merged_ids"] == ["9","14"]
    assert len(merged)==2 and merged[0]["review_reasons"]
    assert verify_partition({"a":dict(prior_ids=["9","14"])},{"b":dict(prior_ids=["14"])})
    assert not verify_partition({"a":merged[0]}, {"b":merged[1]})


def test_grouped_and_no_cross_work_copy():
    original = "Prove every continuous image of a compact metric space is compact."
    tasks = [dict(book=slug,id=slug,prompt_latex=prompt,source_pages=[20],number="1")
             for slug,prompt in [("rudin_shuxuefenxi","证明紧集的连续像是紧集。"),
                                 ("rudin_principles_retyped",original),
                                 ("stein_fourier",original),
                                 ("liao_fufenxi","求此解析函数的全部零点。")]]
    pending = []
    kept = split_questions(tasks,pending)
    assert [r["split"] for r in kept] == ["train","train","test"]
    assert kept[0]["split_group"] == kept[1]["split_group"]
    assert pending[0]["id"]=="stein_fourier"


def test_review_inputs_and_formula_filter(tmp_path):
    d = tmp_path/"review"
    d.mkdir()
    write_jsonl(d/"pending.jsonl",[dict(id="q", book="demo", source_pages=[1],source_sha256="abc",
                                      prompt_latex="试证此等式。",review_reasons=["check_ocr"])])
    write_jsonl(d/"body.jsonl",[])
    r, = collect(tmp_path,pending=True)
    assert r["flags"] == {"check_ocr":"pending"}
    assert not list(excerpts("If x = ???, this is not a complete mathematical statement and cannot be used as a paragraph by itself."))


def test_translation_and_hurwitz_groups():
    from book_pipeline.rebuild import problem_family
    def family(book, number, page):
        return problem_family(dict(book=book,number=number,source_pages=[page],id=book+number))
    assert family("rudin_principles_retyped","1.4",32) == family("rudin_shuxuefenxi","4",23)
    assert family("rudin_principles_retyped","1.4",32) != family("rudin_shuxuefenxi","4",42)
    assert family("liao_fufenxi","10",109) == family("liao_fufenxi","21",109)
    assert verify_partition({"a":{"family_id":"x"}},{"b":{"family_id":"x"}})


def test_packing_detects_stale_metadata(tmp_path):
    from book_pipeline.dataset import pack_records
    from book_pipeline.verify_export import packing_matches
    batch = [{"text_latex":"有界闭集"}, {"text_latex":"compact set"}]
    meta = pack_records(batch,tmp_path/"visual.bin")
    assert packing_matches(tmp_path,"visual",batch)
    meta["padding_tokens"] += 1
    (tmp_path/"visual.json").write_text(json.dumps(meta))
    assert not packing_matches(tmp_path,"visual",batch)
