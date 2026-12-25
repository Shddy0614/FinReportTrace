import io
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

from finreporttrace.analysis import by_industry, mapping, read_table
from finreporttrace.cli import arguments, main
from finreporttrace.corpus import build_corpus
from finreporttrace.results import score
from finreporttrace.storage import read_json, write_json


class FakePair:
    metadata = {"test": True}

    def __init__(self, args):
        pass

    def __call__(self, text):
        return {"bino_score": 1.0, "crit": 0.0, "text": text}


class BrokenPair(FakePair):
    def __call__(self, text):
        raise RuntimeError("failure for testing")


class RunTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "results/default/both"
        self.args = arguments().parse_args(["detect", str(self.root)])
        self.paths = []
        for i in range(4):
            name = f"2024060{i+1}-DEMO-990001-sample"
            path = self.root / (name + "_corpus.json")
            write_json(path, build_corpus("## 1. 经营\n" + "虚构文本" * 25, name))
            self.paths.append(path)

    def test_resume_and_single(self):
        score(self.paths[:3], self.root, self.args, FakePair)
        self.args.resume = True
        summary = score(self.paths, self.root, self.args, FakePair)
        self.assertEqual(summary["reports"], 4)
        snapshots = {f.name: f.read_bytes() for f in self.run.glob("_*")}
        score(self.paths, self.root, self.args, lambda args: self.fail("reloaded models"))
        self.args.rebuild = True
        score(self.paths[:1], self.root, self.args, FakePair)
        self.assertEqual(snapshots, {f.name: f.read_bytes() for f in self.run.glob("_*")})
        self.assertEqual(len(read_table(self.run / "_scores.csv")), 4)
        self.assertEqual(read_table(self.run / "_years.csv")[0]["reports"], "4")
        self.assertNotIn("虚构文本", "".join(f.read_text(encoding="utf-8") for f in self.run.iterdir()))

    def test_failure_retried(self):
        with redirect_stderr(io.StringIO()):
            bad = score(self.paths, self.root, self.args, BrokenPair)
        self.assertEqual(len(bad["failed"]), 4)
        self.assertEqual(bad["reports"], 0)
        self.assertEqual(score(self.paths, self.root, self.args, FakePair)["reports"], 4)

    def test_changed_configuration_and_corpus(self):
        score(self.paths, self.root, self.args, FakePair)
        self.args.max_tokens = 64
        with self.assertRaisesRegex(ValueError, "settings"):
            score(self.paths, self.root, self.args, FakePair)
        self.args.max_tokens = 512
        data = read_json(self.paths[0])
        data["layers"]["detection_units"][0]["text"] += "new content"
        write_json(self.paths[0], data)
        with self.assertRaisesRegex(ValueError, "Corpus changed"):
            score(self.paths, self.root, self.args, FakePair)

    def test_missing_body_and_invalid_paths(self):
        p = self.paths[0]
        write_json(p, build_corpus("## 摘要\n" + "摘要" * 33, "front"))
        with self.assertRaisesRegex(ValueError, "No body"):
            score([p], self.root, self.args, FakePair)
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(["detect", str(p), "--run", "../secret"]), 1)
        self.assertFalse(self.run.exists())

    def test_analysis_and_industry(self):
        score(self.paths, self.root, self.args, FakePair)
        csv_path = Path(__file__).resolve().parents[1] / "examples" / "industries.csv"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(
                main(["analyze", "--output", str(self.root), "--industry", str(csv_path)]), 0
            )
        self.assertEqual(read_json(self.run / "sw_industry.json")["matched"], 4)
        self.assertEqual(mapping(csv_path, "sw")["990002"], "模拟软件")
        table = by_industry(self.run / "_reports.csv", csv_path, "csrc", self.run)
        self.assertIsNone(table["metrics"]["crit"]["eta_squared"])

    def test_atomic_replace(self):
        p = self.root / "a.json"
        write_json(p, {"previous": 1})
        with self.assertRaises(ValueError):
            write_json(p, {"new": float("nan")})
        self.assertEqual(read_json(p), {"previous": 1})

    def test_mixed_corpus_settings(self):
        obj = read_json(self.paths[0])
        obj["settings"]["counter"] = "bert"
        write_json(self.paths[0], obj)
        with self.assertRaisesRegex(ValueError, "Mixed corpus"):
            score(self.paths, self.root, self.args, FakePair)
        self.assertFalse(self.run.exists())

    def test_debug_isolated_from_main(self):
        from unittest.mock import patch
        from finreporttrace.results import score as real_score

        def stub(paths, root, args):
            return real_score(paths, root, args, FakePair)

        argv = ["detect", str(self.root), "--output", str(self.root)]
        with patch("finreporttrace.cli.score", side_effect=stub):
            self.assertEqual(main(argv), 0)
            self.assertEqual(main(argv + ["--debug"]), 0)
        self.assertEqual(read_json(self.run / "_summary.json")["reports"], 4)
        debug = self.root / "results/default-debug/both/_summary.json"
        self.assertEqual(read_json(debug)["reports"], 3)
