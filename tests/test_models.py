"""Optional network-free tests with tiny randomly initialized local Qwen models."""

import importlib.util
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from finreporttrace.cli import main
from finreporttrace.detectors import score_logits
from finreporttrace.storage import read_json


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("torch", "transformers")),
    "optional inference dependencies not installed",
)
class ModelTests(unittest.TestCase):
    def test_metrics_match_reference(self):
        import torch

        torch.manual_seed(123)
        a, b = torch.randn(65, 12), torch.randn(65, 12)
        ids = torch.randint(0, 12, (65,))
        p, q = a.double().softmax(-1), b.double().log_softmax(-1)
        nll = -q[:-1].gather(1, ids[1:, None]).flatten()
        cross = -(p * q).sum(-1)
        var = (p * q.square()).sum(-1) - cross.square()
        expected = (cross[:-1].sum() - nll.sum()) / var[:-1].sum().sqrt()
        actual = score_logits(a, b, ids)
        self.assertAlmostEqual(actual["bino_score"], (nll.mean() / cross.mean()).item(), places=5)
        self.assertAlmostEqual(actual["crit"], expected.item(), places=5)
        self.assertEqual(set(score_logits(a, b, ids, "binoculars")), {"bino_score"})
        self.assertEqual(set(score_logits(a, b, ids, "fast-detect-gpt")), {"crit"})

    def test_offline_cpu_pair(self):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

        demo = Path(__file__).resolve().parents[1] / "examples/demo.md"
        words = ["[PAD]", "[UNK]", "[EOS]"] + sorted(set(demo.read_text(encoding="utf-8")))
        vocab = {word: n for n, word in enumerate(words)}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
        tok = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]"
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(2):
                torch.manual_seed(i + 100)
                model = Qwen2ForCausalLM(
                    Qwen2Config(
                        vocab_size=len(vocab),
                        hidden_size=32,
                        intermediate_size=64,
                        num_hidden_layers=1,
                        num_attention_heads=4,
                        num_key_value_heads=2,
                        max_position_embeddings=512,
                        pad_token_id=0,
                        bos_token_id=2,
                        eos_token_id=2,
                    )
                )
                model.save_pretrained(root / str(i))
                tok.save_pretrained(root / str(i))
            opts = ["--observer", str(root / "0"), "--performer", str(root / "1"), "--offline"]
            self.assertEqual(main(["download", *opts]), 0)
            argv = ["detect", str(demo), *opts, "--device", "cpu", "--max-tokens", "36", "--output", tmp]
            self.assertEqual(main(argv), 0)
            self.assertEqual(main(argv + ["--resume"]), 0)
            summary = read_json(root / "results/default/both/_summary.json")
            self.assertEqual(summary["units"], 2)
            self.assertEqual(summary["truncated"], 2)
            self.assertTrue(all(math.isfinite(x) for x in summary["unit_mean"].values()))
