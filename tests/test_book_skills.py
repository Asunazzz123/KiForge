import shutil
import pytest
from book_pipeline.harness import skills
from book_pipeline.harness.runner import version


def test_skill_integrity_and_cache_key(tmp_path,monkeypatch):
    before=version()
    root=tmp_path/"skills"
    shutil.copytree(skills.ROOT,root)
    monkeypatch.setattr(skills,"ROOT",root)
    path=root/"math-transcription"/"SKILL.md"
    try:
        path.write_text(path.read_text()+"\nCheck fixture.\n")
        skills.read.cache_clear()
        assert before!=version()
        assert "Check fixture." in skills.instructions("reader_b")
        assert "Check fixture." not in skills.instructions("semantic")
        path.write_text("missing metadata")
        skills.read.cache_clear()
        with pytest.raises(ValueError):
            version()
    finally:
        skills.read.cache_clear()


def test_unknown_stage_does_not_load_user_file():
    with pytest.raises(KeyError):
        skills.instructions("../other")
    with pytest.raises(ValueError):
        skills.read("../other")
