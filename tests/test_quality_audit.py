import json
from types import SimpleNamespace
from unittest.mock import Mock

from book_pipeline.quality_audit import locate, review, signals


def test_body_misclassified():
    flags = signals({"prompt_latex": "十y=（5十か・・・6ャ十7m）；\n定义1.16 设xER，令"})
    assert set(flags) == {"no_explicit_task", "formula_start", "body_heading", "suspect_symbols"}
    assert not signals({"prompt_latex": "Prove that every compact subset is closed."})
    assert not signals({"text_latex": "CHAPTER 1\nA vector space."})
    assert "possible_exercise" in signals({"text_latex": "习题\n1. 证明下列命题"})


def test_crop_requires_anchors():
    observations = [dict(x=.1, y=i*.04, height=.02, width=.6, text=f"unique line {i}", confidence=.5)
                    for i in range(24)]
    assert locate("unique line 12", observations) is None
    bounds = locate("unique line 12\nunique line 13", observations)
    assert 0 < bounds[0] < .48 < .54 < bounds[1] < 1


def answer(kind="problem", **extra):
    payload = dict(kind=kind, verdict="ok", evidence="visible", **extra)
    choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(payload)))
    return SimpleNamespace(model="actual", choices=[choice])


def test_blind_read_and_disagreement(tmp_path):
    client = Mock()
    create = client.chat.completions.create
    create.side_effect = [answer(), answer("mixed", transcription="body here"), answer("body")]
    (tmp_path / "crop.png").write_bytes(b"example")
    r = dict(expected="problem", number="2", text="bad OCR", flags={}, images=[{"file":"crop.png"}])
    review(r, tmp_path, client, "text", "vision")
    assert "bad OCR" not in str(create.call_args_list[1])
    assert "body here" in str(create.call_args_list[2])
    assert r["status"] == "manual_review"
    assert r["vision"]["reported_model"] == "actual"


def test_failed_vision_never_passes(tmp_path):
    client = Mock()
    client.chat.completions.create.side_effect = [answer(), answer()]
    (tmp_path / "crop.png").write_bytes(b"example")
    r = dict(expected="problem", number="2", text="example", flags={}, images=[{"file":"crop.png"}])
    review(r, tmp_path, client, "text", "vision")
    assert r["vision"]["error"] == "ValueError"
    assert r["status"] == "manual_review"
    assert "comparison" not in r
