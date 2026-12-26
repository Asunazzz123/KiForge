"""Run the book harness with .env loaded and legacy key configuration normalized."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv()

# .env values occasionally include typographic quotes; strip only wrapping quotes.
for _name in ("BOOK_AUDIT_BASE_URL", "BOOK_AUDIT_KEY_ENV", "BOOK_AUDIT_MODEL", "BOOK_AUDIT_KEY", "DEEPSEEK_API_KEY"):
    _value = os.getenv(_name)
    if _value:
        os.environ[_name] = _value.strip().strip("“”\"'")

# Normalize the known OpenAI-compatible route when /v1 is omitted.
_base_url = os.getenv("BOOK_AUDIT_BASE_URL", "").rstrip("/")
if _base_url.endswith("/openai"):
    _base_url += "/v1"
    os.environ["BOOK_AUDIT_BASE_URL"] = _base_url

# The host runs behind a SOCKS proxy that httpx cannot use without socksio.
# The audit endpoint is explicit, so bypass inherited proxies for this launcher.
for _proxy_name in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy"):
    os.environ.pop(_proxy_name, None)

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
legacy_key = os.getenv("BOOK_AUDIT_KEY_ENV", "")
if legacy_key and not _ENV_NAME.fullmatch(legacy_key):
    # Older pilot .env files stored the literal key in BOOK_AUDIT_KEY_ENV.
    # Normalize in memory only; never print or persist the secret.
    if not os.getenv("BOOK_AUDIT_KEY"):
        os.environ["BOOK_AUDIT_KEY"] = legacy_key
    os.environ["BOOK_AUDIT_KEY_ENV"] = "BOOK_AUDIT_KEY"
    print("Normalized legacy literal key configuration; rotate the exposed credential.", file=sys.stderr)

from book_pipeline.harness.__main__ import main

raise SystemExit(main())
