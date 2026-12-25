import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

from finreporttrace.cli import main
from finreporttrace.corpus import build_corpus
from finreporttrace.storage import read_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class CorpusTests(unittest.TestCase):
    def test_snapshot(self):
        expected = read_json(EXAMPLES / "demo_corpus.json")
        expected.pop("source_hash")
        result = build_corpus((EXAMPLES / "demo.md").read_text(encoding="utf-8"), "demo")
        self.assertEqual(result, expected)
        layers = result["layers"]
        self.assertEqual(
            [u["content_type"] for u in layers["detection_units"]], ["front", "body", "body", "forecast"]
        )
        self.assertEqual(len(layers["paragraphs"]), 5)

    def test_long_paragraph_and_lineage(self):
        text = ("交付稳定。生产效率提高！" * 92) + "最后一句也应完整保留"
        result = build_corpus("## 一、分析\n" + text, "报告", budget=41)
        units = result["layers"]["detection_units"]
        self.assertTrue(all(u["chars"] <= 41 for u in units))
        self.assertEqual("".join(u["text"] for u in units), text)
        self.assertEqual(result["layers"]["paragraphs"][0]["source_line_ids"], [1])
        for unit in units:
            span = unit["spans"][0]
            self.assertEqual(text[span["start"] : span["end"]], unit["text"])

    def test_metadata_and_scopes(self):
        text = """# 深度报告
## 目录
## 一、经营
正文有效
## 风险提示
### 子节
排除内容
## 二、盈利预测
预测内容
### 预测子节
继续预测
## 三、经营
经营恢复
![图](x.jpg)
|表格|
短
"""
        layers = build_corpus(text, "x", min_chars=3)["layers"]
        self.assertEqual(
            [u["content_type"] for u in layers["detection_units"]],
            ["body", "forecast", "forecast", "body"],
        )
        reasons = {line["exclude_reason"] for line in layers["clean_lines"]}
        self.assertTrue({"image_ref", "table_markdown", "skip_section", "short_paragraph"} <= reasons)

    def test_masking(self):
        source = "## 1. 经营\n青屿智造990001"
        layers = build_corpus(source, "demo", min_chars=2, replacements=["青屿智造", "990001"])["layers"]
        self.assertEqual(layers["paragraphs"][0]["text"], "公司A公司A")
        self.assertIn("990001", layers["raw_md_lines"][1]["raw_text"])

    def test_nested_heading_after_toc(self):
        doc = "# 目 录\n忽略的目录内容\n## 公司经营\n只保留这里的正文"
        layers = build_corpus(doc, "demo", min_chars=3)["layers"]
        self.assertEqual([p["text"] for p in layers["paragraphs"]], ["只保留这里的正文"])
        self.assertEqual(layers["detection_units"][0]["content_type"], "body")

    def test_markdown_discovery_and_rebuild(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            md = base / "inputs" / "x" / "auto" / "x.md"
            cmd = ["parse", str(base / "inputs"), "--output", tmp, "--filter-only"]
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(cmd), 1)
            md.parent.mkdir(parents=True)
            md.write_text("## 1. 经营\n" + "制造" * 80, encoding="utf-8")
            self.assertEqual(main(cmd), 0)
            self.assertEqual(main(cmd), 0)
            md.write_text("## 2. 经营\n" + "上市" * 80, encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(cmd), 1)
            self.assertEqual(main(cmd + ["--rebuild"]), 0)
            self.assertEqual(read_json(base / "corpus/x_corpus.json")["stats"]["n_body"], 1)
