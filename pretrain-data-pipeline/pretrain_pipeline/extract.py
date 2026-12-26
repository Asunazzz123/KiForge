from __future__ import annotations

import re
import unicodedata
from html.parser import HTMLParser

_IGNORED = {"head", "script", "style", "noscript", "template", "svg", "canvas", "nav", "footer", "aside", "form"}
_BLOCKS = {"p", "div", "section", "article", "main", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre", "br", "tr", "td", "th"}
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
_CHARSET = re.compile(br"charset\s*=\s*['\"]?\s*([a-zA-Z0-9._-]+)", re.I)


def decode_html(data: bytes) -> str:
    """BOM first, then declared charset, then UTF-8, then a lossy Windows-1252 fallback."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig", errors="replace")
    declared = _CHARSET.search(data[:8192])
    if declared:
        encoding = declared.group(1).decode("ascii", errors="ignore")
        # A meta charset is a hint, not permission to execute or trust arbitrary codecs.
        try:
            return data.decode(encoding, errors="strict")
        except (LookupError, UnicodeDecodeError):
            pass
    try:
        return data.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


class _ContentParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._buffer: list[str] = []
        self._ignored_tags: list[str] = []
        self._math_depth = 0
        self._annotation_depth = 0
        self._math_buffer: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._math_depth:
            if tag == "annotation":
                self._annotation_depth = 1
                self._math_buffer = []
            elif tag not in {"mi", "mo", "mn", "mrow", "msup", "msub", "mfrac", "mtext", "mspace"}:
                self._math_depth += 1
            return
        if tag == "math":
            self._math_depth = 1
            return
        classes = set((dict(attrs).get("class") or "").split())
        if self._ignored_tags:
            if tag not in _VOID:
                self._ignored_tags.append(tag)
            return
        if tag in _IGNORED or "anchor" in classes or "katex-html" in classes:
            self._ignored_tags.append(tag)
            return
        if tag in _BLOCKS:
            self._flush()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _BLOCKS and not self._ignored_tags:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if self._math_depth:
            if tag == "annotation" and self._annotation_depth:
                self._annotation_depth = 0
                self._buffer.append("$" + re.sub(r"\s+", " ", "".join(self._math_buffer)).strip() + "$")
            elif not self._annotation_depth and tag not in {"mi", "mo", "mn", "mrow", "msup", "msub", "mfrac", "mtext", "mspace"}:
                self._math_depth = max(0, self._math_depth - 1)
            return
        if self._ignored_tags:
            if self._ignored_tags[-1] == tag:
                self._ignored_tags.pop()
            return
        if tag in _BLOCKS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._math_depth:
            if self._annotation_depth:
                self._math_buffer.append(data)
            return
        if not self._ignored_tags:
            self._buffer.append(data)

    def _flush(self) -> None:
        text = "".join(self._buffer)
        self._buffer.clear()
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            self.parts.append(text)

    def result(self) -> str:
        self._flush()
        return "\n".join(self.parts)


class _ScopedBodyExtractor(HTMLParser):
    """Capture ShokaX/Hexo's `div.body.md` article body, excluding tag lists."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.parts: list[str] = []
        self.started = False
        self.depth = 0
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = set((dict(attrs).get("class") or "").split())
        void = tag in {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
        if not self.started:
            if tag == "div" and {"body", "md"}.issubset(classes):
                self.started = True
                self.depth = 1
            return
        if self.skip_depth:
            if not void:
                self.skip_depth += 1
            return
        if tag in _IGNORED or "tags" in classes or "anchor" in classes:
            self.skip_depth = 1
            return
        self.parts.append(self.get_starttag_text())
        if not void:
            self.depth += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.started and not self.skip_depth:
            self.parts.append(self.get_starttag_text())

    def handle_endtag(self, tag: str) -> None:
        if not self.started:
            return
        if self.skip_depth:
            self.skip_depth -= 1
            return
        self.parts.append(f"</{tag}>")
        self.depth -= 1
        if self.depth <= 0:
            self.started = False

    def handle_data(self, data: str) -> None:
        if self.started and not self.skip_depth:
            self.parts.append(data)

    def handle_entityref(self, name: str) -> None:
        if self.started and not self.skip_depth:
            self.parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self.started and not self.skip_depth:
            self.parts.append(f"&#{name};")

    def result(self) -> str | None:
        return "".join(self.parts) if self.parts else None


def extract_html(html: str) -> str:
    """Extract visible block text without running scripts or fetching subresources.

    ShokaX/Hexo articles are scoped to their body container when present. The
    fallback remains a deterministic general HTML baseline, not a replacement
    for trafilatura or Resiliparse on arbitrary production HTML.
    """
    scoped = _ScopedBodyExtractor()
    scoped.feed(html)
    scoped.close()
    parser = _ContentParser()
    body = scoped.result()
    parser.feed(body if body is not None else html)
    parser.close()
    return parser.result()


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(" " if unicodedata.category(char) == "Cc" and char not in "\n\t" else char for char in text)
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    # Preserve paragraphs but collapse blank lines and horizontal whitespace.
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
