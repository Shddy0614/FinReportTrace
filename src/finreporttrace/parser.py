"""Discover source documents and adapt the MinerU pipeline CLI."""

import os
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from .corpus import build_corpus
from .storage import atomic, digest, file_digest, read_json, safe_name, write_json


def mineru_command(name):
    command = shutil.which(name)
    if command:
        return command
    for folder in (Path(sys.executable).parent, Path(sys.executable).parent / "Scripts"):
        exe = folder / (name + ".exe" if os.name == "nt" else name)
        if exe.is_file():
            return str(exe)
    raise RuntimeError(f"{name} missing. Install finreporttrace[pdf] or supply Markdown.")


def mineru_env(offline):
    env = os.environ.copy()
    if offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        if env.get("MINERU_MODEL_SOURCE") != "local":
            env["MINERU_MODEL_SOURCE"] = "huggingface"
    return env


def pdf_to_md(source, root, offline, rebuild=False):
    """Only reuse a successful extraction from identical PDF bytes."""
    cache = root / "mineru" / file_digest(source)
    cached = cache / "report.md"
    if cached.is_file() and not rebuild:
        return cached
    exe = mineru_command("mineru")
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as tmp:
        subprocess.run(
            [exe, "-p", str(source.resolve()), "-o", tmp, "-b", "pipeline", "-l", "ch", "-m", "auto"],
            check=True,
            env=mineru_env(offline),
        )
        found = list(Path(tmp).rglob("*.md"))
        if len(found) != 1:
            raise ValueError(f"MinerU produced {len(found)} Markdown files for {source}")
        text = found[0].read_text(encoding="utf-8-sig")
        if not text.strip():
            raise ValueError("Empty MinerU output")
        with atomic(cached) as out:
            out.write(text)
    return cached


def sources(path, filter_only=False):
    def allowed(p):
        return p.is_file() and (
            p.suffix.lower() == ".md" or (not filter_only and p.suffix.lower() == ".pdf")
        )

    files = (
        sorted(p for p in path.rglob("*") if allowed(p))
        if path.is_dir()
        else [path] if allowed(path) else []
    )
    if not files:
        raise ValueError(
            f"No input found at {path}. Supply Markdown" + ("." if filter_only else " or PDF.")
        )
    names = [p.stem.casefold() for p in files]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate report names. Separate the datasets or select one file.")
    return files


@lru_cache(maxsize=1)
def _dictionary(path, modified):
    raw = read_json(path)
    if isinstance(raw, list):
        raw = {str(row["股票代码"]).zfill(6): row["高置信替换词表"] for row in raw}
    return raw


def masking_terms(path, report_id):
    if not path:
        return None
    raw = _dictionary(path, path.stat().st_mtime_ns)
    code = re.search(r"(?<!\d)\d{6}(?!\d)", report_id)
    if not code:
        raise ValueError(f"Missing six-digit stock code in {report_id}")
    key = code.group()
    if key not in raw or not isinstance(raw[key], list):
        raise ValueError(f"Missing masking dictionary entry for {key}")
    return [key, *raw[key]]


def prepare(source, root, options, tokenizer=None):
    name = safe_name(source.stem)
    md = (
        pdf_to_md(source, root, options.offline, options.rebuild)
        if source.suffix.lower() == ".pdf"
        else source
    )
    text = md.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"Empty document: {source}")
    terms = masking_terms(options.mask, name)
    key = digest([text, options.budget, options.min_chars, options.counter, terms, 1])
    target = root / "corpus" / (name + "_corpus.json")
    if target.is_file() and not options.rebuild:
        previous = read_json(target)
        if previous.get("source_hash") == key:
            return target
        raise ValueError(f"{name} changed. Use --rebuild or a different --output.")
    corpus = build_corpus(
        text,
        name,
        tokenizer=tokenizer,
        budget=options.budget,
        min_chars=options.min_chars,
        replacements=terms,
    )
    corpus["source_hash"] = key
    write_json(target, corpus)
    return target
