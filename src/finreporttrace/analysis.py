"""Report-weighted, descriptive industry comparisons using caller-supplied labels."""

import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

from .storage import write_csv, write_json

SYSTEMS = {"csrc": ("P0207",), "sw": ("P0218", "P0211", "P0203")}


def read_table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def mapping(path, system):
    order = SYSTEMS[system]
    latest = {}
    for row in read_table(path):
        version = row["IndustryClassificationID"]
        if version not in order or not row["IndustryName1"].strip():
            continue
        code = row["Symbol"].strip().zfill(6)
        rank = (-order.index(version), row["EndDate"])
        if code not in latest or rank > latest[code][0]:
            latest[code] = rank, row["IndustryName1"]
    if not latest:
        raise ValueError(f"No industry labels for {system}")
    return {code: pair[1] for code, pair in latest.items()}


def by_industry(reports, table, system, output):
    labels = mapping(table, system)
    joined = []
    unmatched = 0
    for row in read_table(reports):
        name = row["report_id"]
        year = re.match(r"(?:19|20)\d\d", name)
        code = re.search(r"(?<!\d)\d{6}(?!\d)", name)
        industry = labels.get(code[0]) if code else None
        if not year or not industry:
            unmatched += 1
            continue
        joined.append(dict(row, year=year[0], industry=industry))
    if not joined:
        raise ValueError("No matches. Use YYYYMMDD-broker-123456-title report IDs.")
    result = {"system": system, "matched": len(joined), "unmatched": unmatched, "metrics": {}}
    for col in ("bino_score", "crit"):
        rows = [row for row in joined if row.get(col)]
        if not rows:
            continue
        groups = defaultdict(list)
        years = defaultdict(list)
        for row in rows:
            groups[row["industry"]].append(float(row[col]))
            years[row["year"]].append(row)
        overall = statistics.fmean(float(row[col]) for row in rows)
        means = {label: statistics.fmean(xs) for label, xs in groups.items()}
        between = sum(len(xs) * (means[k] - overall) ** 2 for k, xs in groups.items())
        total = sum((float(row[col]) - overall) ** 2 for row in rows)
        yearly = {}
        for year, sample in sorted(years.items()):
            yearly[year] = {
                "n": len(sample),
                "raw": statistics.fmean(float(r[col]) for r in sample),
                "adjusted": overall
                + statistics.fmean(float(r[col]) - means[r["industry"]] for r in sample),
            }
        result["metrics"][col] = {
            "eta_squared": between / total if total else None,
            "industry_means": means,
            "years": yearly,
        }
    if not result["metrics"]:
        raise ValueError("No valid score columns")
    write_csv(output / f"{system}_reports.csv", list(joined[0]), joined)
    write_json(output / f"{system}_industry.json", result)
    return result
