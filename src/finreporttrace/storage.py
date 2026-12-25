"""Portable file formats, stable run identifiers and atomic replacements."""

import csv
import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_name(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or value in (".", "..")
        or re.search(r'[/\\:*?"<>|\x00-\x1f]', value)
        or value.endswith((" ", "."))
    ):
        raise ValueError(f"Invalid report or run name: {value!r}")
    return value


@contextmanager
def atomic(path, encoding="utf-8"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(
        mode="w", encoding=encoding, newline="", dir=path.parent, prefix=".frt-", delete=False
    )
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def write_json(path, obj):
    with atomic(path) as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def write_csv(path, fields, rows):
    with atomic(path, "utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
