"""Offline example. All supplied numerical scores are synthetic test fixtures."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finreporttrace.analysis import by_industry  # noqa: E402
from finreporttrace.corpus import build_corpus  # noqa: E402
from finreporttrace.results import summarize  # noqa: E402
from finreporttrace.storage import read_json, write_json  # noqa: E402


def demo():
    examples = ROOT / "examples"
    corpus = build_corpus((examples / "demo.md").read_text(encoding="utf-8"), "demo")
    expected = read_json(examples / "demo_corpus.json")
    expected.pop("source_hash")
    if corpus != expected:
        raise RuntimeError("Example corpus differs from the documented snapshot")
    print("Verified four layers:", corpus["stats"])
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        write_json(folder / "run.json", {"config": {"method": "both"}, "synthetic": True})
        for year, code, bino, crit in [
            (2023, "990001", 1.02, -0.4),
            (2023, "990002", 1.07, -0.6),
            (2024, "990001", 1.03, -0.3),
            (2024, "990002", 1.04, -0.5),
        ]:
            name = f"{year}0601-DEMO-{code}-sample"
            row = {"unit_id": name + "_u0001", "bino_score": bino, "crit": crit}
            write_json(
                folder / (name + "_scores.json"),
                {
                    "report_id": name,
                    "units": [row],
                    "status": "complete",
                    "n_units": 1,
                    "n_scored": 1,
                    "synthetic": True,
                },
            )
        summary = summarize(folder)
        print("Synthetic scores only:", summary)
        for system in ["csrc", "sw"]:
            table = by_industry(folder / "_reports.csv", examples / "industries.csv", system, folder)
            print(system, "matched", table["matched"])
            if table["matched"] != 4:
                raise RuntimeError("Synthetic industry match failed")
    print("OK. No model weights used.")


if __name__ == "__main__":
    demo()
