from __future__ import annotations

import gzip
import ipaddress
import http.client
import io
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from pretrain_pipeline import fetch
from pretrain_pipeline.config import validate_config


@pytest.fixture(autouse=True)
def no_public_network(monkeypatch):
    """Hard-fail the suite if production code attempts a non-loopback connection."""
    original_connect = socket.socket.connect

    def guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) else str(address)
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        if ip is None or not ip.is_loopback:
            raise AssertionError(f"Test attempted non-loopback connection (public, private, or hostname): {address!r}")
        return original_connect(self, address)

    original_http_connect = http.client.HTTPConnection.connect

    def guarded_http_connect(self):
        try:
            ip = ipaddress.ip_address(self.host)
        except ValueError:
            ip = None
        if self.host != "localhost" and (ip is None or not ip.is_loopback):
            raise AssertionError(f"Test attempted HTTP connection to non-loopback host: {self.host!r}")
        return original_http_connect(self)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(http.client.HTTPConnection, "connect", guarded_http_connect)


class FakeResponse(io.BytesIO):
    def __init__(self, payload: bytes, headers: dict[str, str]) -> None:
        super().__init__(payload)
        self.headers = headers


class TestReadLimited:
    def test_plain_response_is_returned_without_truncation(self):
        response = FakeResponse(b"abcdef", {})
        assert fetch._read_limited(response, 6) == b"abcdef"
        with pytest.raises(ValueError, match="exceeds 6 byte limit"):
            fetch._read_limited(FakeResponse(b"abcdefg", {}), 6)

    def test_gzip_response_is_decompressed_before_limit_check(self):
        payload = gzip.compress("你好，world".encode("utf-8") * 20, mtime=0)
        response = FakeResponse(payload, {"Content-Encoding": "gzip"})
        expected = "你好，world".encode("utf-8") * 20
        assert len(payload) < len(expected)
        assert fetch._read_limited(response, len(expected)) == expected

    def test_gzip_decompressed_payload_over_limit_is_rejected(self):
        payload = gzip.compress(b"x" * 10_000, mtime=0)
        response = FakeResponse(payload, {"Content-Encoding": "gzip"})
        with pytest.raises(ValueError, match="Decompressed response exceeds 100 byte limit"):
            fetch._read_limited(response, 100)

    def test_truncated_gzip_fails_instead_of_returning_partial_content(self):
        payload = gzip.compress(b"complete payload" * 100, mtime=0)
        response = FakeResponse(payload[:-8], {"Content-Encoding": "gzip"})
        with pytest.raises((EOFError, OSError)):
            fetch._read_limited(response, 10_000)


def test_opener_pins_validated_ip_and_never_resolves_again(monkeypatch):
    resolutions = []
    connections = []

    def public_addresses(host):
        resolutions.append(host)
        return ["8.8.8.8"]

    def fake_create_connection(address, timeout=None, source_address=None):
        connections.append((address, timeout, source_address))
        return object()

    def unexpected_dns(*args, **kwargs):
        raise AssertionError("Pinned connection attempted a second DNS resolution")

    monkeypatch.setattr(fetch, "_public_addresses", public_addresses)
    monkeypatch.setattr(socket, "create_connection", fake_create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", unexpected_dns)
    opener = fetch._opener("http://example.test:8080/article", verify_tls=True)
    handler = next(item for item in opener.handlers if isinstance(item, fetch._PinnedHTTPHandler))
    connection = fetch._PinnedHTTPConnection("example.test:8080", handler.addresses)

    connection._connect_validated(("example.test", 8080), timeout=2.0)

    assert resolutions == ["example.test"]
    assert connections == [(("8.8.8.8", 8080), 2.0, None)]
    assert connection.host == "example.test" and connection.port == 8080  # Original Host/port are retained.
    assert not any(isinstance(item, fetch.urllib.request.ProxyHandler) and item.proxies
                   for item in opener.handlers)


class LocalServer:
    def __init__(self):
        self.requests = []
        self.lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                with owner.lock:
                    owner.requests.append((self.path, self.headers.get("User-Agent", "")))
                if self.path == "/robots.txt":
                    body = (
                        "User-agent: *\n"
                        "Disallow: /blocked\n"
                        "Disallow: /private-redirect\n"
                        "Allow: /\n"
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                elif self.path in {"/blocked", "/private-redirect"}:
                    body = b"should never be fetched"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                elif self.path == "/redirect-private":
                    self.send_response(302)
                    self.send_header("Location", owner.private_url + "/secret")
                    self.end_headers()
                    return
                elif self.path == "/redirect-public":
                    self.send_response(302)
                    self.send_header("Location", owner.public_url + "/final")
                    self.end_headers()
                    return
                elif self.path == "/secret":
                    body = b"PRIVATE SECRET"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                elif self.path == "/missing-robots":
                    body = b"robots response"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                else:
                    body = b"<html><body><p>Local article text with enough words to process.</p></body></html>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.public_url = f"http://127.0.0.1:{self.server.server_port}"
        self.private_url = f"http://localhost:{self.server.server_port}"

    def start(self):
        self.thread.start()
        return self

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def paths(self):
        with self.lock:
            return [path for path, _ in self.requests]

    def user_agents(self):
        with self.lock:
            return [ua for _, ua in self.requests]


@pytest.fixture
def local_server():
    server = LocalServer().start()
    try:
        yield server
    finally:
        server.close()


def url_file(tmp_path: Path, urls: list[str]) -> Path:
    path = tmp_path / "urls.txt"
    path.write_text("\n".join(["# offline test URLs", *urls]) + "\n", encoding="utf-8")
    return path


def fetch_config(config_dict, tmp_path, urls, *, respect_robots=True):
    cfg = validate_config(config_dict, config_dir=tmp_path)
    cfg["sources"] = [{"type": "urls", "path": str(url_file(tmp_path, urls))}]
    cfg["fetch"].update(respect_robots=respect_robots, delay_per_host=0.0, timeout=1.0)
    return cfg


@pytest.mark.parametrize(
    ("host", "address", "expected"),
    [
        ("example.test", "8.8.8.8", True),
        ("example.test", "2606:4700:4700::1111", True),
        ("example.test", "127.0.0.1", False),
        ("example.test", "10.0.0.1", False),
        ("example.test", "172.16.0.1", False),
        ("example.test", "192.168.1.1", False),
        ("example.test", "169.254.169.254", False),
        ("example.test", "0.0.0.0", False),
        ("example.test", "::1", False),
        ("example.test", "fc00::1", False),
        ("example.test", "fe80::1", False),
    ],
)
def test_public_host_guard_without_network(monkeypatch, host, address, expected):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [
        (socket.AF_INET6 if ":" in address else socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0))
    ])
    assert fetch._is_public_host(host) is expected


def test_public_host_guard_rejects_mixed_public_private_dns(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0)),
    ])
    assert fetch._is_public_host("mixed.test") is False


def test_public_host_guard_handles_dns_errors(monkeypatch):
    def fail(*args, **kwargs):
        raise socket.gaierror("offline test")
    monkeypatch.setattr(socket, "getaddrinfo", fail)
    with pytest.raises(ValueError, match="Cannot resolve"):
        fetch._is_public_host("missing.test")


def test_robots_disallow_blocks_content_but_allows_other_path(local_server, config_dict, tmp_path, monkeypatch):
    # Only the production SSRF guard is bypassed: the actual HTTP request remains loopback-only.
    monkeypatch.setattr(fetch, "_public_addresses", lambda host: ["127.0.0.1"])
    cfg = fetch_config(config_dict, tmp_path, [local_server.public_url + "/blocked", local_server.public_url + "/allowed"])
    docs, stats = fetch.fetch_urls([Path(cfg["sources"][0]["path"])], cfg)
    assert stats["urls_seen"] == 2
    assert stats["robots_denied"] == 1
    assert stats["private_blocked"] == 0
    assert stats["fetched"] == 1
    assert [doc.url for doc in docs] == [local_server.public_url + "/allowed"]
    paths = local_server.paths()
    assert paths.count("/robots.txt") == 1  # Per-origin cache.
    assert "/blocked" not in paths
    assert "/allowed" in paths
    assert all("pytest-local-only" in ua for ua in local_server.user_agents())


def test_robots_can_be_disabled(local_server, config_dict, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_public_addresses", lambda host: ["127.0.0.1"])
    cfg = fetch_config(config_dict, tmp_path, [local_server.public_url + "/blocked"], respect_robots=False)
    docs, stats = fetch.fetch_urls([Path(cfg["sources"][0]["path"])], cfg)
    assert len(docs) == 1
    assert stats["robots_denied"] == 0
    assert local_server.paths() == ["/blocked"]


def test_missing_robots_does_not_block_fetch(local_server, config_dict, tmp_path, monkeypatch):
    # Serve 404 for robots to exercise fail-open behavior, then allow the content request.
    original = local_server.server.RequestHandlerClass

    class MissingRobotsHandler(original):
        def do_GET(self):
            if self.path == "/robots.txt":
                with local_server.lock:
                    local_server.requests.append((self.path, self.headers.get("User-Agent", "")))
                self.send_response(404)
                self.end_headers()
            else:
                super().do_GET()

    local_server.server.RequestHandlerClass = MissingRobotsHandler
    monkeypatch.setattr(fetch, "_public_addresses", lambda host: ["127.0.0.1"])
    cfg = fetch_config(config_dict, tmp_path, [local_server.public_url + "/missing-robots"])
    docs, stats = fetch.fetch_urls([Path(cfg["sources"][0]["path"])], cfg)
    assert len(docs) == 1 and stats["fetched"] == 1
    assert local_server.paths() == ["/robots.txt", "/missing-robots"]


def test_duplicate_and_invalid_urls_are_not_fetched(local_server, config_dict, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_public_addresses", lambda host: ["127.0.0.1"])
    allowed = local_server.public_url + "/allowed"
    cfg = fetch_config(config_dict, tmp_path, [allowed, allowed, "file:///etc/passwd", "not-a-url"])
    docs, stats = fetch.fetch_urls([Path(cfg["sources"][0]["path"])], cfg)
    assert len(docs) == 1
    assert stats["urls_seen"] == 4
    assert stats["fetched"] == 1
    assert stats["robots_denied"] == 0
    assert stats["failed"] + stats["private_blocked"] == 2
    assert local_server.paths().count("/allowed") == 1


def test_private_url_is_blocked_before_any_http_request(local_server, config_dict, tmp_path):
    """Regression: SSRF validation must precede robots.txt retrieval."""
    cfg = fetch_config(config_dict, tmp_path, [local_server.public_url + "/allowed"])
    docs, stats = fetch.fetch_urls([Path(cfg["sources"][0]["path"])], cfg)
    assert docs == []
    assert stats["private_blocked"] == 1
    assert stats["robots_denied"] == 0
    assert local_server.paths() == []


@pytest.mark.parametrize("address", ["127.0.0.1", "10.0.0.1", "169.254.169.254", "[::1]"])
def test_private_addresses_blocked_without_network(tmp_path, config_dict, address):
    cfg = fetch_config(config_dict, tmp_path, [f"http://{address}/secret"], respect_robots=False)
    docs, stats = fetch.fetch_urls([Path(cfg["sources"][0]["path"])], cfg)
    assert docs == []
    assert stats["private_blocked"] == 1
    assert stats["failed"] == 0


def test_private_redirect_target_is_blocked(local_server, config_dict, tmp_path, monkeypatch):
    # Initial public URL is allowed; a redirect to loopback must never be requested.
    monkeypatch.setattr(fetch, "_public_addresses", lambda host: ["127.0.0.1"] if host == "127.0.0.1" else [])
    cfg = fetch_config(config_dict, tmp_path, [local_server.public_url + "/redirect-private"])
    docs, stats = fetch.fetch_urls([Path(cfg["sources"][0]["path"])], cfg)
    assert docs == []
    assert stats["private_blocked"] == 1
    assert "/secret" not in local_server.paths()


def test_public_redirect_is_followed(local_server, config_dict, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_public_addresses", lambda host: ["127.0.0.1"])
    cfg = fetch_config(config_dict, tmp_path, [local_server.public_url + "/redirect-public"])
    docs, stats = fetch.fetch_urls([Path(cfg["sources"][0]["path"])], cfg)
    assert len(docs) == 1
    assert docs[0].url == local_server.public_url + "/final"
    assert stats["fetched"] == 1
    assert "/final" in local_server.paths()
