from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from pretrain_pipeline import clean
from pretrain_pipeline.clean import (
    _gopher_flags,
    identify_language,
    load_blocked_terms,
    mask_pii,
    process_text,
    quality_score,
)
from pretrain_pipeline.extract import decode_html, extract_html, normalize_text


class TestHtmlExtraction:
    def test_extracts_visible_blocks_and_entities(self):
        html = """
        <html><head><title>Not body</title><style>.x{}</style></head><body>
        <nav>menu</nav><main><h1>Heading &amp; title</h1>
        <p>Hello <b>world</b> &lt;tag&gt;.</p><script>alert('bad')</script>
        <style>bad</style><noscript>bad</noscript><template>bad</template>
        <svg><text>bad</text></svg><canvas>bad</canvas><form>bad</form>
        <footer>bad</footer><aside>bad</aside></main></body></html>
        """
        assert extract_html(html).splitlines() == ["Heading & title", "Hello world <tag>."]

    def test_inline_tags_do_not_add_spaces_and_br_separates_lines(self):
        assert extract_html("<p>anti<em>dis</em>establishment<br>next</p>") == (
            "antidisestablishment\nnext"
        )

    def test_empty_and_comment_only_html(self):
        assert extract_html("") == ""
        assert extract_html("<!-- hidden --><script>x</script>") == ""

    def test_nested_ignored_content_stays_hidden(self):
        assert extract_html("<script>outer<div>inner</div>tail</script><p>shown</p>") == "shown"

    def test_shokax_article_scope_excludes_chrome_and_tags(self):
        html = """
        <div id="sidebar">sidebar noise</div>
        <article class="post block"><div class="body md">
        <h1 id="topic"><a class="anchor" href="#topic">#</a> Topic</h1>
        <p>Useful <code>body</code> text.</p>
        <div class="tags"><a>tag noise</a></div>
        </div><footer>license noise</footer></article>
        <div class="post-nav">navigation noise</div>
        """
        assert extract_html(html).splitlines() == ["Topic", "Useful body text."]

    def test_mathml_annotation_is_preserved_without_duplicate_rendering(self):
        html = (
            '<p>Formula '
            '<span class="katex"><span class="katex-mathml"><math><semantics><mrow>'
            '<mi>x</mi><mo>+</mo><mn>1</mn>'
            '<annotation encoding="application/x-tex">x + 1</annotation>'
            '</mrow></semantics></math></span>'
            '<span class="katex-html" aria-hidden="true"><span>x</span>+1</span></span> end.</p>'
        )
        assert extract_html(html) == "Formula $x + 1$ end."


class TestDecodeHtml:
    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            (b"\xef\xbb\xbf<p>caf\xc3\xa9</p>", "<p>café</p>"),
            ("<p>你好</p>".encode("utf-16"), "<p>你好</p>"),
            (b'<meta charset="windows-1252"><p>caf\xe9</p>', '<meta charset="windows-1252"><p>café</p>'),
            (b"<meta charset='utf-8'><p>caf\xc3\xa9</p>", "<meta charset='utf-8'><p>café</p>"),
            (b"<p>caf\xe9</p>", "<p>café</p>"),
            (b'<meta charset="not-a-codec"><p>ok</p>', '<meta charset="not-a-codec"><p>ok</p>'),
            (b'<meta charset="utf-8"><p>caf\xe9</p>', '<meta charset="utf-8"><p>café</p>'),
        ],
    )
    def test_encoding_precedence_and_fallback(self, payload, expected):
        assert decode_html(payload) == expected

    def test_unknown_declared_charset_falls_back_to_utf8(self):
        assert decode_html(b'<meta charset="x-unknown"><p>\xe4\xbd\xa0</p>') == (
            '<meta charset="x-unknown"><p>你</p>'
        )


class TestNormalize:
    def test_nfkc_newlines_controls_and_horizontal_whitespace(self):
        assert normalize_text("  ＡＢＣ\t foo\r\nbar\rbaz\x00  ") == "ABC foo\nbar\nbaz"

    def test_preserves_single_paragraph_break_and_collapses_excess(self):
        assert normalize_text("one\n\n\ntwo\n\n\nthree") == "one\n\ntwo\n\nthree"

    def test_empty_after_whitespace(self):
        assert normalize_text(" \t\r\n ") == ""


class TestPii:
    def test_masks_email_phone_and_valid_ipv4_with_counts(self):
        text, counts = mask_pii("Mail a.b+tag@example.co.uk, call +1 (212) 555-0199 or 8.8.8.8")
        assert counts == {"email": 1, "phone": 1, "ip": 1}
        assert text.count("|||EMAIL_ADDRESS|||") == 1
        assert text.count("|||PHONE_NUMBER|||") == 1
        assert text.count("|||IP_ADDRESS|||") == 1
        assert "example.co.uk" not in text and "8.8.8.8" not in text

    def test_valid_ipv4_before_sentence_punctuation_is_masked(self):
        text, counts = mask_pii("The server is 8.8.8.8.")
        assert counts == {"ip": 1}
        assert text == "The server is |||IP_ADDRESS|||."

    def test_invalid_ipv4_is_not_masked(self):
        text, counts = mask_pii("bad 999.1.2.3 and version 1.2.3.4.5 and x1.2.3.4")
        assert text == "bad 999.1.2.3 and version 1.2.3.4.5 and x1.2.3.4"
        assert counts == {}

    @pytest.mark.parametrize("address", ["0.0.0.0", "10.0.0.1", "127.0.0.1", "255.255.255.255"])
    def test_all_syntactically_valid_ipv4_values_are_masked(self, address):
        assert mask_pii(address) == ("|||IP_ADDRESS|||", {"ip": 1})

    def test_mask_can_be_disabled_through_process_text(self):
        args = dict(min_words=1, max_words=100, min_quality=0.0, languages=["en"],
                    language_threshold=0.0, blocked_terms=set(), max_line_repetition=1.0)
        raw = ("The researchers and the participants explained that they were working with several members "
               "of the community and they described their observations at 8.8.8.8")
        text, flags, metadata = process_text(raw, mask_pii_enabled=False, **args)
        assert "8.8.8.8" in text
        assert metadata["pii_counts"] == {}
        assert flags == []

    def test_empty_process_text(self):
        text, flags, metadata = process_text(
            " \n ", min_words=1, max_words=10, min_quality=0.0, languages=["en"],
            language_threshold=0.0, mask_pii_enabled=True, blocked_terms=set(),
            max_line_repetition=1.0,
        )
        assert (text, flags, metadata) == ("", ["empty"], {})


class TestLanguageHeuristic:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("the and of to in a is that for it as was with be by on are", "en"),
            ("le la les des de du et à un une en que qui dans pour pas sur", "fr"),
            ("der die das und in den von zu mit sich des auf für ist im dem", "de"),
            ("el la los las de del y en un una que por para con no se al es", "es"),
            ("这是一个中文段落，用于测试语言识别功能。", "zh"),
        ],
    )
    def test_supported_language_detection(self, text, expected):
        language, confidence, backend = identify_language(text)
        assert language == expected
        assert 0.0 < confidence <= 0.99
        assert backend == "heuristic"

    def test_empty_and_unrecognized_text(self):
        assert identify_language("12345 !!!") == ("und", 0.0, "heuristic")

    def test_fasttext_models_are_cached_per_path_without_cross_talk(self, tmp_path, monkeypatch):
        loaded = []

        def load_model(path):
            loaded.append(path)
            language, score = ("en", 0.91) if path.endswith("en.bin") else ("fr", 0.83)
            return SimpleNamespace(predict=lambda text, k=1: ([f"__label__{language}"], [score]))

        monkeypatch.setitem(sys.modules, "fasttext", SimpleNamespace(load_model=load_model))
        monkeypatch.setattr(clean, "_LANGUAGE_MODELS", {})
        en_path, fr_path = str(tmp_path / "en.bin"), str(tmp_path / "fr.bin")

        assert identify_language("hello world", en_path) == ("en", 0.91, "fasttext")
        assert identify_language("bonjour monde", fr_path) == ("fr", 0.83, "fasttext")
        assert identify_language("hello again", en_path) == ("en", 0.91, "fasttext")
        assert loaded == [en_path, fr_path]

    def test_language_confidence_boundary_rejects_below_threshold(self):
        _, confidence, _ = identify_language("the and")
        args = dict(min_words=1, max_words=100, min_quality=0.0, languages=["en"],
                    language_threshold=confidence + 0.001, mask_pii_enabled=False,
                    blocked_terms=set(), max_line_repetition=1.0)
        _, flags, _ = process_text("the and", **args)
        assert "language" in flags

    def test_blocked_terms_are_casefolded_and_ignored_in_comments(self, tmp_path):
        path = tmp_path / "blocked.txt"
        path.write_text("# comment\n\nForbidden\nsecond\n", encoding="utf-8")
        assert load_blocked_terms(str(path)) == {"forbidden", "second"}
        assert load_blocked_terms(None) == set()
        _, flags, _ = process_text(
            "the and FORBIDDEN", min_words=1, max_words=100, min_quality=0.0,
            languages=["en"], language_threshold=0.0, mask_pii_enabled=False,
            blocked_terms={"forbidden"}, max_line_repetition=1.0,
        )
        assert "blocked_term" in flags


class TestGopherRules:
    @staticmethod
    def flags(text, **kwargs):
        options = {"min_words": 5, "max_words": 100, "max_line_repetition": 0.3}
        options.update(kwargs)
        return _gopher_flags(text, **options)

    def test_clean_text_has_no_flags(self):
        flags, features = self.flags("This is a normal English paragraph. It has several words.")
        assert flags == []
        assert features["word_count"] == 10
        assert features["alphabetic_ratio"] == 1.0

    def test_word_count_lower_and_upper_boundaries(self):
        assert "word_count" in self.flags("one two three")[0]
        assert "word_count" not in self.flags("one two three four five")[0]
        assert "word_count" not in self.flags("one two three four", min_words=1, max_words=4)[0]
        assert "word_count" in self.flags("one two three four five", min_words=1, max_words=4)[0]

    def test_mean_word_length_flags(self):
        assert "mean_word_length" in self.flags("a b c d e")[0]
        assert "mean_word_length" in self.flags("extraordinarily tremendous incomprehensible internationalization")[0]

    def test_tex_commands_do_not_trigger_prose_word_length_rule(self):
        text = "this is a normal english paragraph with enough useful words. " * 3
        text += r" $\extremelylonglatexcommandwithoutspaces$"
        flags, _ = self.flags(text)
        assert "mean_word_length" not in flags
        mixed = "这是中文技术文章，包含 GPU RL IO A800 等常见缩写。" * 3
        flags, _ = self.flags(mixed)
        assert "mean_word_length" not in flags

    def test_symbol_heavy_text_flags_alphabetic_ratio(self):
        assert "alphabetic_ratio" in self.flags("12345 67890 !!! ??? ----")[0]

    def test_ellipsis_line_ratio(self):
        assert "ellipsis_lines" in self.flags("one two three...\nfour five six...\nseven eight nine...")[0]
        assert "ellipsis_lines" not in self.flags(
            "one two three...\nfour five six seven eight nine.\nten eleven twelve thirteen fourteen.\nfifteen sixteen seventeen."
        )[0]

    def test_repeated_lines_ratio_and_document_frequency(self):
        flags, features = self.flags("same line\nsame line\nunique words")
        assert "repeated_lines" in flags
        assert features["repeated_line_ratio"] == pytest.approx(1 / 3)
        assert "repeated_lines" not in self.flags("same line\nunique words", max_line_repetition=1 / 3)[0]

    def test_quality_score_is_bounded_and_sensitive_to_punctuation(self):
        features = {"alphabetic_ratio": 1.0, "repeated_line_ratio": 0.0}
        plain = quality_score("the and of to in", "en", features)
        punctuated = quality_score("The and of to in. It was with them.", "en", features)
        assert 0 <= plain <= punctuated <= 1
        extreme = {**features, "alphabetic_ratio": 0.0, "repeated_line_ratio": 1.0}
        assert quality_score("the and of to in", "en", extreme) == pytest.approx(0.35)
