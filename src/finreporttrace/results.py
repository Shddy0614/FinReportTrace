"""Versioned scoring, retryable checkpoints and deterministic full-run summaries."""

import math
import re
import statistics
import sys
from pathlib import Path

from . import __version__
from .detectors import Pair
from .storage import digest, read_json, safe_name, write_csv, write_json

FIELDS = {"both": ("bino_score", "crit"), "binoculars": ("bino_score",), "fast-detect-gpt": ("crit",)}
COLUMNS = [
    "report_id",
    "unit_id",
    "chars",
    "tokens",
    "original_tokens",
    "truncated",
    "bino_score",
    "crit",
]


def configuration(args):
    keys = (
        "method",
        "observer",
        "performer",
        "observer_revision",
        "performer_revision",
        "max_tokens",
        "device",
        "placement",
    )
    return {"version": __version__, **{key: getattr(args, key) for key in keys}}


def load_inputs(paths):
    seen = set()
    pending = []
    settings = None
    for path in paths:
        obj = read_json(path)
        current = obj.get("settings", {"counter": "legacy"})
        if settings is not None and current != settings:
            raise ValueError("Mixed corpus settings. Separate the input datasets.")
        settings = current
        name = safe_name(obj["report_id"])
        if name.casefold() in seen:
            raise ValueError(f"Duplicate report ID: {name}")
        seen.add(name.casefold())
        units = [u for u in obj["layers"]["detection_units"] if u["content_type"] == "body"]
        if any(not u["text"].strip() for u in units) or len({u["unit_id"] for u in units}) != len(units):
            raise ValueError(f"Empty text or duplicate unit ID in {path}")
        pending.append((name, path, digest([obj.get("settings"), units]), len(units)))
    if not pending or not any(row[3] for row in pending):
        raise ValueError("No body units found. Check section headings or --min-chars.")
    return pending, settings


def _complete(report, method):
    rows = report.get("units", [])
    return (
        report.get("status") == "complete"
        and bool(rows)
        and len(rows) == report["n_units"] == report["n_scored"]
        and len({row["unit_id"] for row in rows}) == len(rows)
        and all(
            all(isinstance(row.get(k), (float, int)) and math.isfinite(row[k]) for k in FIELDS[method])
            for row in rows
        )
    )


def score_document(name, units, detector, method, key):
    rows, errors = [], []
    for unit in units:
        uid = unit["unit_id"]
        try:
            outcome = detector(unit["text"])
            if not all(math.isfinite(outcome[k]) for k in FIELDS[method]):
                raise ValueError("Non-finite model output")
            row = {"unit_id": uid, "chars": len(unit["text"])}
            row.update({k: outcome[k] for k in COLUMNS[3:] if k in outcome})
            rows.append(row)
        except Exception as exc:
            errors.append({"unit_id": uid, "error": type(exc).__name__})
            print(f"{name} / {uid}: {type(exc).__name__}: {exc}", file=sys.stderr)
    status = "failed" if errors else "complete" if units else "no_body"
    return {
        "schema": 1,
        "report_id": name,
        "input_hash": key,
        "status": status,
        "n_units": len(units),
        "n_scored": len(rows),
        "units": rows,
        "errors": errors,
    }


def score(paths, root, args, factory=Pair):
    pending, settings = load_inputs(paths)
    cfg = dict(configuration(args), corpus=settings)
    run = root / "results" / safe_name(args.run) / args.method
    manifest = run / "run.json"
    previous = read_json(manifest) if manifest.exists() else None
    if previous and previous["config"] != cfg:
        raise ValueError("Run settings changed. Choose a new --run name.")
    if not previous and run.exists() and any(run.glob("*_scores.json")):
        raise ValueError("Missing run.json. Choose a new --run name.")
    todo = []
    for name, path, key, n in pending:
        target = run / (name + "_scores.json")
        if target.exists():
            old = read_json(target)
            same = old["input_hash"] == key
            if not same and not args.rebuild:
                raise ValueError(f"Corpus changed for {name}. Use --rebuild or change --run.")
            if (
                same
                and not args.rebuild
                and (_complete(old, args.method) or (not n and old["status"] == "no_body"))
            ):
                continue
        todo.append((name, path, key, n, target))
    if todo:
        detector = factory(args) if any(t[3] for t in todo) else None
        metadata = detector.metadata if detector else previous["engine"]
        if previous and previous["engine"] != metadata:
            raise ValueError("Model revision or device changed. Choose a new --run name.")
        write_json(manifest, {"config": cfg, "engine": metadata})
        for name, path, key, n, target in todo:
            obj = read_json(path)
            units = [u for u in obj["layers"]["detection_units"] if u["content_type"] == "body"]
            if digest([obj.get("settings"), units]) != key:
                raise ValueError(f"Input changed during scoring: {name}")
            report = score_document(name, units, detector, args.method, key)
            write_json(target, report)
            print(f"{name}: {report['status']} ({report['n_scored']}/{n})")
    else:
        print("Already scored. Rebuilding full summary without loading models.")
    return summarize(run)


def summarize(run):
    run = Path(run)
    manifest = read_json(run / "run.json")
    method = manifest["config"]["method"]
    reports, rows, failed, empty = [], [], [], []
    for path in sorted(run.glob("*_scores.json")):
        report = read_json(path)
        name = report["report_id"]
        if path.name != name + "_scores.json":
            raise ValueError(f"Mismatched report ID: {path.name}")
        if report["status"] == "no_body":
            empty.append(name)
        elif not _complete(report, method):
            failed.append(name)
        else:
            units = report["units"]
            rows.extend(dict(unit, report_id=name) for unit in units)
            reports.append(
                {
                    "report_id": name,
                    "n_units": len(units),
                    **{k: statistics.fmean(u[k] for u in units) for k in FIELDS[method]},
                }
            )
    summary = {
        "reports": len(reports),
        "units": len(rows),
        "failed": failed,
        "no_body": empty,
        "truncated": sum(bool(row.get("truncated")) for row in rows),
        "unit_mean": {},
        "report_mean": {},
        "pearson_r": None,
    }
    if rows:
        for field in FIELDS[method]:
            summary["unit_mean"][field] = statistics.fmean(r[field] for r in rows)
            summary["report_mean"][field] = statistics.fmean(r[field] for r in reports)
        if method == "both" and all(len({r[k] for r in rows}) > 1 for k in FIELDS[method]):
            summary["pearson_r"] = statistics.correlation(
                [r["bino_score"] for r in rows], [r["crit"] for r in rows]
            )
    years = {}
    for report in reports:
        label = re.match(r"(?:19|20)\d\d", report["report_id"])
        if label:
            years.setdefault(label[0], []).append(report)
    yearly = []
    for year, sample in sorted(years.items()):
        n_units = sum(r["n_units"] for r in sample)
        row = {"year": year, "reports": len(sample), "units": n_units}
        for k in FIELDS[method]:
            row[k + "_report_mean"] = statistics.fmean(r[k] for r in sample)
            row[k + "_unit_mean"] = math.fsum(r[k] * r["n_units"] for r in sample) / n_units
        yearly.append(row)
    summary["reports_without_year"] = len(reports) - sum(len(s) for s in years.values())
    fields = [k + suffix for k in FIELDS[method] for suffix in ("_report_mean", "_unit_mean")]
    write_csv(run / "_years.csv", ["year", "reports", "units", *fields], yearly)
    write_csv(run / "_scores.csv", COLUMNS, rows)
    write_csv(run / "_reports.csv", ["report_id", "n_units", *FIELDS[method]], reports)
    write_json(run / "_summary.json", summary)
    print(
        f"{run}: {len(reports)} complete reports, {len(rows)} units, "
        f"{len(failed)} failed, {len(empty)} without body"
    )
    return summary
