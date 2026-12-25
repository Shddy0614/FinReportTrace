"""FinReportTrace command line."""

import argparse
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import __version__
from .analysis import by_industry
from .detectors import BASE, INSTRUCT, bert_tokenizer, download
from .parser import mineru_command, prepare, sources
from .results import FIELDS, score, summarize
from .storage import read_json, safe_name


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def model_options(parser):
    parser.add_argument("--observer", default=BASE, help="Model ID or local directory")
    parser.add_argument("--performer", default=INSTRUCT, help="Model ID or local directory")
    parser.add_argument("--observer-revision", default="main")
    parser.add_argument("--performer-revision", default="main")


def input_options(parser):
    parser.add_argument("input", type=Path, help="File or directory")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--counter", choices=("chars", "bert"), default="chars")
    parser.add_argument("--budget", type=positive, default=510)
    parser.add_argument("--min-chars", type=positive, default=50)
    parser.add_argument("--filter-only", action="store_true", help="Find Markdown files only")
    parser.add_argument("--mask", type=Path, help="Local JSON dictionary for layers 3 and 4")
    parser.add_argument("--workers", type=positive, default=1)
    parser.add_argument("--rebuild", action="store_true", help="Recompute selected inputs")
    parser.add_argument("--offline", action="store_true", help="Use cached models only")


def identify_run(parser):
    parser.add_argument("--method", choices=tuple(FIELDS), default="both")
    parser.add_argument("--run", default="default", help="Isolated experiment name")


def arguments():
    cli = argparse.ArgumentParser(
        prog="finreporttrace", description="Trace Chinese research text and compute raw scores."
    )
    cli.add_argument("--version", action="version", version=__version__)
    subs = cli.add_subparsers(dest="command", required=True)
    parse = subs.add_parser("parse", help="Build a four-layer corpus from Markdown or PDF")
    input_options(parse)
    detect = subs.add_parser("detect", help="Score corpus JSON, Markdown or PDF")
    input_options(detect)
    identify_run(detect)
    model_options(detect)
    detect.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    detect.add_argument("--placement", choices=("staged", "resident"), default="staged")
    detect.add_argument("--max-tokens", type=positive, default=512)
    detect.add_argument("--resume", action="store_true", help="Reuse successful reports (default)")
    selection = detect.add_mutually_exclusive_group()
    selection.add_argument("--debug", action="store_true", help="First three inputs, isolated run")
    selection.add_argument("--sample", type=positive, help="Random subset, isolated run")
    detect.add_argument("--seed", type=int, default=42)
    fetch = subs.add_parser("download", help="Prepare model caches")
    model_options(fetch)
    fetch.add_argument("--target", choices=("pair", "bert", "mineru", "all"), default="pair")
    fetch.add_argument("--offline", action="store_true", help="Check cached pair or BERT locally")
    stats = subs.add_parser("analyze", help="Rebuild full summaries and optional industry tables")
    identify_run(stats)
    stats.add_argument("--output", type=Path, default=Path("runs"))
    stats.add_argument("--industry", type=Path, help="Industry mapping CSV")
    stats.add_argument("--system", choices=("csrc", "sw", "both"), default="both")
    return cli


def fetch_models(args):
    if args.offline and args.target in ("mineru", "all"):
        raise ValueError("Test cached MinerU via parse --offline with a PDF")
    if args.target in ("pair", "all"):
        for model, rev in (
            (args.observer, args.observer_revision),
            (args.performer, args.performer_revision),
        ):
            folder = Path(model) if Path(model).is_dir() else Path(download(model, rev, args.offline))
            if not (folder / "config.json").is_file() or not any(folder.glob("*.safetensors")):
                raise ValueError(f"Missing model files in {folder}")
            index = folder / "model.safetensors.index.json"
            if index.exists() and any(
                not (folder / file).is_file() for file in read_json(index)["weight_map"].values()
            ):
                raise ValueError(f"Missing model shard in {folder}")
            print(folder)
    if args.target in ("bert", "all"):
        bert_tokenizer(args.offline)
        print("BERT tokenizer ready")
    if args.target in ("mineru", "all"):
        subprocess.run(
            [mineru_command("mineru-models-download"), "-s", "huggingface", "-m", "pipeline"], check=True
        )


def corpus_inputs(args):
    path = args.input
    if args.command == "detect" and not args.filter_only:
        files = (
            sorted(path.rglob("*_corpus.json"))
            if path.is_dir()
            else ([path] if path.is_file() and path.suffix.lower() == ".json" else [])
        )
        if files and path.is_dir() and any(p.suffix.lower() in (".md", ".pdf") for p in path.rglob("*")):
            raise ValueError("Mixed sources and corpora. Select one input directory.")
    else:
        files = []
    if not files:
        files = sources(path, args.filter_only)
    if args.command == "detect":
        if args.max_tokens < 2:
            raise ValueError("--max-tokens must be at least 2")
        if args.resume and args.rebuild:
            raise ValueError("Choose either --resume or --rebuild")
        if args.debug:
            args.run += "-debug"
            files = files[:3]
        elif args.sample:
            args.run += f"-sample-{args.sample}-{args.seed}"
            files = sorted(random.Random(args.seed).sample(files, min(len(files), args.sample)))
        safe_name(args.run)
    if files[0].suffix.lower() == ".json":
        return files
    tokenizer = bert_tokenizer(args.offline) if args.counter == "bert" else None

    def convert(file):
        return prepare(file, args.output, args, tokenizer)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        return list(executor.map(convert, files))


def execute(args):
    if args.command == "download":
        fetch_models(args)
        return 0
    if args.command == "analyze":
        folder = args.output / "results" / safe_name(args.run) / args.method
        summary = summarize(folder)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if args.industry:
            for system in ("csrc", "sw") if args.system == "both" else (args.system,):
                stats = by_industry(folder / "_reports.csv", args.industry, system, folder)
                print(f"{system}: {stats['matched']} matched, {stats['unmatched']} unmatched")
        return int(bool(summary["failed"]))
    paths = corpus_inputs(args)
    if args.command == "parse":
        for path in paths:
            print(path, read_json(path)["stats"])
        return 0
    summary = score(paths, args.output, args)
    return int(bool(summary["failed"]))


def main(argv=None):
    args = arguments().parse_args(argv)
    try:
        return execute(args)
    except ImportError as exc:
        print(f"{exc}. Install the detection extra: pip install -e '.[detect]'", file=sys.stderr)
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"FinReportTrace: {exc}", file=sys.stderr)
    return 1
