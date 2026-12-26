from __future__ import annotations

import gzip
import hashlib
import http.client
import ipaddress
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

from .extract import decode_html
from .io import read_jsonl
from .models import RawDocument

_TEXT_SUFFIXES = {".txt", ".md", ".html", ".htm", ".xhtml"}
_REDIRECTS = {301, 302, 303, 307, 308}


class _PrivateAddressError(ValueError):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _public_addresses(host: str) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Cannot resolve host {host!r}") from exc
    if not infos:
        raise ValueError(f"Host {host!r} resolved to no addresses")
    addresses = []
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global:
            raise _PrivateAddressError(f"Non-public host: {host}")
        if str(address) not in addresses:
            addresses.append(str(address))
    return addresses


def _is_public_host(host: str) -> bool:
    try:
        return bool(_public_addresses(host))
    except _PrivateAddressError:
        return False


class _PinnedConnectionMixin:
    def _pin_connections(self, host: str, addresses: list[str], kwargs: dict) -> None:
        super().__init__(host, **kwargs)
        self._validated_addresses = addresses
        # http.client otherwise resolves the hostname again, allowing DNS rebinding.
        self._create_connection = self._connect_validated

    def _connect_validated(self, address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None):
        last_error = None
        for ip in self._validated_addresses:
            try:
                return socket.create_connection((ip, address[1]), timeout, source_address)
            except OSError as exc:
                last_error = exc
        raise OSError(f"All validated addresses failed for {self.host}") from last_error


class _PinnedHTTPConnection(_PinnedConnectionMixin, http.client.HTTPConnection):
    def __init__(self, host: str, addresses: list[str], **kwargs) -> None:
        self._pin_connections(host, addresses, kwargs)


class _PinnedHTTPSConnection(_PinnedConnectionMixin, http.client.HTTPSConnection):
    def __init__(self, host: str, addresses: list[str], **kwargs) -> None:
        self._pin_connections(host, addresses, kwargs)


class _PinnedHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, addresses: list[str]) -> None:
        super().__init__()
        self.addresses = addresses

    def http_open(self, req):
        return self.do_open(lambda host, **kwargs: _PinnedHTTPConnection(host, self.addresses, **kwargs), req)


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, addresses: list[str], context: ssl.SSLContext) -> None:
        super().__init__(context=context)
        self.addresses = addresses

    def https_open(self, req):
        return self.do_open(lambda host, **kwargs: _PinnedHTTPSConnection(host, self.addresses, **kwargs), req)


def _opener(url: str, verify_tls: bool) -> urllib.request.OpenerDirector:
    parsed = urllib.parse.urlsplit(url)
    if not parsed.hostname:
        raise ValueError("URL has no host")
    addresses = _public_addresses(parsed.hostname)
    context = ssl.create_default_context() if verify_tls else ssl._create_unverified_context()
    # Pin validated IPs, preserve original Host/SNI, disable implicit redirects
    # and disable environment proxies (which would bypass the pinned connection).
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _NoRedirect(),
        _PinnedHTTPHandler(addresses), _PinnedHTTPSHandler(addresses, context),
    )


def _validate_public_url(url: str) -> urllib.parse.SplitResult:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("URL must be HTTP(S)")
    if parsed.username or parsed.password:
        raise ValueError("Credentials in URLs are not allowed")
    if not _is_public_host(parsed.hostname):
        raise _PrivateAddressError(f"Non-public host: {parsed.hostname}")
    return parsed


class RobotsCache:
    def __init__(self, user_agent: str, timeout: float, verify_tls: bool) -> None:
        self.user_agent = user_agent
        self.timeout = timeout
        self.verify_tls = verify_tls
        self.cache: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    def allowed(self, url: str) -> bool:
        parsed = _validate_public_url(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self.cache:
            robots_url = origin + "/robots.txt"
            request = urllib.request.Request(robots_url, headers={"User-Agent": self.user_agent})
            current = robots_url
            try:
                for redirect in range(4):
                    request = urllib.request.Request(current, headers={"User-Agent": self.user_agent})
                    try:
                        response = _opener(current, self.verify_tls).open(request, timeout=self.timeout)
                    except urllib.error.HTTPError as exc:
                        if exc.code not in _REDIRECTS:
                            # Standard robots behavior: unavailable 4xx/5xx does not imply permission.
                            self.cache[origin] = None
                            break
                        response = exc
                    with response:
                        if response.getcode() in _REDIRECTS:
                            location = response.headers.get("Location")
                            if not location or redirect == 3:
                                denied = urllib.robotparser.RobotFileParser()
                                denied.disallow_all = True
                                self.cache[origin] = denied
                                return False  # fail closed for unresolved robots redirects
                            current = urllib.parse.urljoin(current, location)
                            try:
                                _validate_public_url(current)
                            except ValueError:
                                denied = urllib.robotparser.RobotFileParser()
                                denied.disallow_all = True
                                self.cache[origin] = denied
                                return False
                            continue
                        payload = _read_limited(response, 1_000_000)
                    parser = urllib.robotparser.RobotFileParser()
                    parser.parse(payload.decode("utf-8", errors="replace").splitlines())
                    self.cache[origin] = parser
                    break
            except (urllib.error.URLError, OSError, ValueError, EOFError, http.client.HTTPException):
                self.cache[origin] = None
        parser = self.cache[origin]
        return True if parser is None else parser.can_fetch(self.user_agent, url)


def _read_limited(response, limit: int) -> bytes:
    if response.headers.get("Content-Encoding") == "gzip":
        # Do not pre-read compressed bytes: GzipFile must see the full stream.
        with gzip.GzipFile(fileobj=response) as stream:
            payload = stream.read(limit + 1)
        if len(payload) > limit:
            raise ValueError(f"Decompressed response exceeds {limit} byte limit")
        return payload
    payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"Response exceeds {limit} byte limit")
    return payload


def fetch_urls(paths: list[Path], config: dict) -> tuple[list[RawDocument], dict]:
    """Small polite fetcher: per-host delay, robots and SSRF guards.

    Not a distributed crawler. Every request resolves and validates public
    addresses, then connects only to those numeric IPs while preserving the
    original Host header and TLS SNI. Implicit redirects and environment proxies
    are disabled so they cannot bypass the validated connection.
    """
    documents: list[RawDocument] = []
    stats: dict = {"urls_seen": 0, "fetched": 0, "failed": 0, "robots_denied": 0, "private_blocked": 0}
    delay = float(config["fetch"]["delay_per_host"])
    timeout = float(config["fetch"]["timeout"])
    max_redirects = int(config["fetch"]["max_redirects"])
    user_agent = str(config["run"]["user_agent"])
    respect_robots = bool(config["fetch"]["respect_robots"])
    robots = RobotsCache(user_agent, timeout, bool(config["fetch"]["verify_tls"]))
    last_request: dict[str, float] = {}
    seen: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                url = line.strip()
                if not url or url.startswith("#"):
                    continue
                stats["urls_seen"] += 1
                if len(documents) + stats["failed"] + stats["robots_denied"] + stats["private_blocked"] >= config["run"]["max_documents"]:
                    return documents, stats
                try:
                    parsed = _validate_public_url(url)
                except _PrivateAddressError:
                    stats["private_blocked"] += 1
                    continue
                except ValueError:
                    stats["failed"] += 1
                    continue
                if url in seen:
                    continue
                seen.add(url)
                if respect_robots and not robots.allowed(url):
                    stats["robots_denied"] += 1
                    continue
                host = parsed.hostname or ""
                wait = delay - (time.monotonic() - last_request.get(host, 0.0))
                if wait > 0:
                    time.sleep(wait)
                current = url
                unsafe_redirect = False
                try:
                    for redirect in range(max_redirects + 1):
                        target_host = urllib.parse.urlsplit(current).hostname or host
                        wait = delay - (time.monotonic() - last_request.get(target_host, 0.0))
                        if wait > 0:
                            time.sleep(wait)
                        last_request[target_host] = time.monotonic()
                        request = urllib.request.Request(current, headers={"User-Agent": user_agent, "Accept-Encoding": "gzip"})
                        try:
                            response = _opener(current, bool(config["fetch"]["verify_tls"])).open(request, timeout=timeout)
                        except urllib.error.HTTPError as exc:
                            if exc.code not in _REDIRECTS:
                                raise
                            response = exc  # HTTPError is also a readable response object.
                        with response:
                            status = response.getcode()
                            if status in _REDIRECTS:
                                location = response.headers.get("Location")
                                if not location:
                                    raise ValueError("Redirect without Location")
                                if redirect == max_redirects:
                                    raise ValueError("Too many redirects")
                                final = urllib.parse.urljoin(current, location)
                                try:
                                    final_parsed = _validate_public_url(final)
                                except _PrivateAddressError:
                                    stats["private_blocked"] += 1
                                    unsafe_redirect = True
                                    break
                                if respect_robots and not robots.allowed(final):
                                    stats["robots_denied"] += 1
                                    break
                                current = final
                                host = final_parsed.hostname or host
                                continue
                            payload = _read_limited(response, 2_000_000)
                            content_type = response.headers.get("Content-Type", "").split(";")[0].lower()
                            suffix = Path(urllib.parse.urlsplit(current).path).suffix.lower()
                            is_html = content_type in {"text/html", "application/xhtml+xml"} or suffix in {".html", ".htm", ".xhtml"}
                            is_text = content_type.startswith("text/") or suffix in _TEXT_SUFFIXES
                            if not (is_html or is_text):
                                raise ValueError(f"Unsupported content type {content_type!r}")
                            body = decode_html(payload) if is_html else payload.decode("utf-8", errors="replace")
                            documents.append(RawDocument(
                                doc_id="url-" + hashlib.sha256(f"{path}\0{current}".encode()).hexdigest()[:20], text=body if not is_html else "",
                                html=body if is_html else "", url=current, source="url",
                                timestamp=response.headers.get("Date", ""),
                            ))
                            stats["fetched"] += 1
                            break
                except (urllib.error.URLError, OSError, ValueError, UnicodeError, EOFError, http.client.HTTPException) as exc:
                    if unsafe_redirect:
                        break
                    stats["failed"] += 1
                    print(f"[fetch] failed {url}: {exc}")
    return documents, stats


def ingest_sources(config: dict) -> tuple[list[RawDocument], dict]:
    docs: list[RawDocument] = []
    stats: dict = {"source_stats": {}, "input_errors": 0}
    for source in config["sources"]:
        path = Path(source["path"])
        kind = source["type"]
        before_errors = stats["input_errors"]
        remaining = config["run"]["max_documents"] - len(docs)
        if kind == "local_jsonl":
            iterator = load_local_jsonl(path, source.get("source", str(path)), source.get("max_bytes"))
        elif kind == "files":
            iterator = load_files(path, source.get("pattern", "*"), source.get("source", path.name), source.get("max_bytes"))
        elif kind == "urls":
            url_config = {**config, "run": {**config["run"], "max_documents": max(0, remaining)}}
            source_docs, fetch_stats = fetch_urls([path], url_config)
            stats.update(fetch_stats)
            iterator = iter(source_docs)
        elif kind in {"warc", "wet"}:
            iterator = load_warc(path, kind, source["source"], source.get("max_bytes", 10_000_000))
        else:
            raise ValueError(f"Unsupported source type: {kind}")
        # Stream only as far as the global document budget; do not materialize a huge source.
        source_docs = list(islice(iterator, max(0, remaining)))
        docs.extend(source_docs)
        stats["source_stats"][str(path)] = {"type": kind, "documents": len(source_docs), "errors": stats["input_errors"] - before_errors}
        if len(docs) >= config["run"]["max_documents"]:
            break
    stats["documents_read"] = len(docs)
    identities: dict[str, str] = {}
    for document in docs:
        content = document.text or document.html
        previous = identities.setdefault(document.doc_id, content)
        if previous != content:
            raise ValueError(f"Duplicate document id {document.doc_id!r} refers to different content; assign unique explicit IDs")
    return docs, stats


def load_local_jsonl(path: Path, default_source: str, max_bytes: int | None = None) -> Iterator[RawDocument]:
    if not path.is_file():
        raise FileNotFoundError(path)
    if max_bytes is not None and path.stat().st_size > max_bytes:
        raise ValueError(f"{path} exceeds max_bytes={max_bytes}")
    for index, record in enumerate(read_jsonl(path)):
        if not isinstance(record, dict) or not isinstance(record.get("text", record.get("html", "")), str):
            raise ValueError(f"{path}: record {index} must contain string 'text' or 'html'")
        identity = f"{default_source}\0{record.get('url', '')}\0{record.get('text', record.get('html', ''))}".encode("utf-8")
        yield RawDocument(
            doc_id=str(record.get("id", "jsonl-" + hashlib.sha256(identity).hexdigest()[:20])),
            text=record.get("text", ""), html=record.get("html", ""),
            url=str(record.get("url", "")), source=str(record.get("source", default_source)),
            timestamp=str(record.get("timestamp", "")), language_hint=str(record.get("language", "")),
            metadata={key: value for key, value in record.items() if key not in {"id", "text", "html", "url", "source", "timestamp", "language"}},
        )


def load_files(directory: Path, pattern: str, default_source: str, max_bytes: int | None = None) -> Iterator[RawDocument]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    for path in sorted(directory.glob(pattern)):
        if not path.is_file() or path.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        if max_bytes is not None and path.stat().st_size > max_bytes:
            raise ValueError(f"{path} exceeds max_bytes={max_bytes}")
        payload = path.read_bytes()
        text = decode_html(payload)
        is_html = path.suffix.lower() in {".html", ".htm", ".xhtml"}
        yield RawDocument(
            doc_id=f"{default_source}-{hashlib.sha256(str(path.relative_to(directory)).encode()).hexdigest()[:16]}", text="" if is_html else text,
            html=text if is_html else "", source=default_source, timestamp="",
        )


def load_warc(path: Path, kind: str, source: str, max_bytes: int | None = 10_000_000) -> Iterator[RawDocument]:
    try:
        from warcio.archiveiterator import ArchiveIterator
    except ImportError as exc:
        raise RuntimeError("WARC/WET input requires the optional dependency: pip install -e '.[warc]'") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:  # type: ignore[arg-type]
        for record in ArchiveIterator(handle):
            if kind == "wet" and record.rec_type != "conversion":
                continue
            if kind == "warc" and record.rec_type != "response":
                continue
            limit = max_bytes if max_bytes is not None else 100_000_000
            payload = record.content_stream().read(limit + 1)
            if len(payload) > limit:
                raise ValueError(f"WARC/WET record exceeds max_bytes={limit}")
            if not payload:
                continue
            headers = record.rec_headers
            content_type = headers.get_header("WARC-Identified-Payload-Type") or ""
            url = headers.get_header("WARC-Target-URI") or ""
            record_id = headers.get_header("WARC-Record-ID", "")
            identity = f"{path}\0{url}\0{record_id}".encode()
            doc_id = "warc-" + hashlib.sha256(identity).hexdigest()[:20]
            if kind == "warc" and ("html" in content_type.lower() or url.lower().split("?")[0].endswith((".html", ".htm"))):
                html = decode_html(payload)
                yield RawDocument(doc_id=doc_id, html=html, url=url, source=source, timestamp=headers.get_header("WARC-Date", ""))
            else:
                # WET records are already plain text, even if the original page was HTML.
                yield RawDocument(doc_id=doc_id, text=payload.decode("utf-8", errors="replace"), url=url, source=source, timestamp=headers.get_header("WARC-Date", ""))
