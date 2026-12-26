from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def ensure_new_output(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {path}; use --overwrite or a new directory")
        if not path.is_dir() or path.is_symlink():
            raise ValueError(f"Refusing to overwrite non-directory or symlink: {path}")


def assert_output_separate(output: Path, source_paths: list[str | Path]) -> None:
    """Never replace an input, its ancestor, or a directory containing inputs."""
    target = output.expanduser().resolve()
    for source in source_paths:
        path = Path(source).expanduser().resolve()
        if path == target or path in target.parents or target in path.parents:
            raise ValueError(f"Output {target} overlaps input {path}")


def prepare_output(path: Path, overwrite: bool) -> Path:
    """Refuse partial reuse: atomically replace only an explicitly requested run directory."""
    # Check the unresolved path first: resolve() would hide a symlink.
    requested = path.expanduser().absolute()
    if requested.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {requested}")
    path = requested.resolve()
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {path}; use --overwrite")
        if not path.is_dir():
            raise ValueError(f"Refusing to overwrite non-directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".{path.name}.tmp-", dir=path.parent))


def commit_output(staging: Path, destination: Path, overwrite: bool) -> None:
    if destination.expanduser().absolute().is_symlink():
        raise ValueError(f"Refusing to replace symlink: {destination}")
    destination = destination.resolve()
    if not overwrite and destination.exists():
        raise FileExistsError(destination)
    if overwrite and destination.exists():
        backup = destination.with_name(f".{destination.name}.old-{os.getpid()}")
        destination.rename(backup)
        try:
            staging.rename(destination)
        except Exception:
            backup.rename(destination)
            raise
        # Do not recursively delete arbitrary computed paths. Leave the previous run as a backup.
        print(f"Previous run retained at {backup}")
    else:
        staging.rename(destination)


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:  # type: ignore[arg-type]
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    if path.suffix == ".gz":
        # Suppress filename and timestamp so identical records produce identical bytes.
        with path.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as handle:
                    for record in records:
                        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                        count += 1
    else:
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                count += 1
    return count


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] * (high - position) + ordered[high] * (position - low)
