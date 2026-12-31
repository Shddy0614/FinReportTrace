# FinReportTrace

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.8.0](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C?style=flat&logo=pytorch&logoColor=white)](configs/constraints-tested.txt)
[![Transformers 4.57.6](https://img.shields.io/badge/Transformers-4.57.6-FFD21E?style=flat)](configs/constraints-tested.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/Shddy0614/FinReportTrace/ci.yml?branch=main&style=flat&label=CI)](https://github.com/Shddy0614/FinReportTrace/actions/workflows/ci.yml)

**AI-Generated Text Detection in Chinese Brokerage Research Reports**

Parse brokerage reports, build a four-layer corpus and compare two AI text detection methods.

[中文](README.md) · [Quick start](#quick-start) · [Documentation](#documentation) · [Sample data](#sample-data)

---

FinReportTrace turns Chinese brokerage reports into a traceable text corpus. Each detection unit points to paragraph spans and original Markdown lines. Use the parser on its own, or compute two raw statistics from the same Qwen model pair.

**Interpretation.** Neither score estimates the percentage of text written by AI. No English decision thresholds or unvalidated probability mappings are applied. The methods share the same inputs and models.

## Quick start

Run from the repository root on Python 3.10 or newer. The demo uses only the standard library.

```bash
python scripts/demo.py
```

Expect 27 input lines, five paragraphs, four units and two body units. The demo checks a deterministic corpus snapshot and uses synthetic numbers for aggregation and industry matching. No inference or network access is needed.

## Install only what you use

Use a virtual environment. Python 3.10–3.12 is recommended for the optional dependencies.

```bash
python -m pip install -e .
finreporttrace parse examples/demo.md
finreporttrace parse data/mineru_output --filter-only --workers 4
```

The output in `runs/corpus/` contains four layers: source lines, cleaning decisions, paragraphs and detection units. The default budget is 510 characters. Use `--counter bert` with the detection extra for BERT token counting. Long paragraphs are split with source offsets. Only body units are scored.

For PDFs, install `python -m pip install -e ".[pdf]"` and run `finreporttrace parse examples/demo.pdf --output runs/pdf-demo`. MinerU loads its pipeline models on first use. For local detection:

```bash
python -m pip install -e ".[detect]"
finreporttrace download
finreporttrace detect runs/corpus --method both --offline
finreporttrace analyze
```

The default observer and performer are Qwen2.5-7B and Qwen2.5-7B-Instruct. Allow tens of GB for weights. CPU uses FP32. CUDA uses FP16 and moves one model at a time to the GPU by default. Use `--placement resident` only if both models fit. To process PDFs directly with `detect`, install both extras.

## Results

- A lower Binoculars score and a higher Fast-DetectGPT discrepancy indicate more model-like writing under their respective assumptions.
- `runs/results/default/both/` holds a manifest, per-document JSON checkpoints, unit and report CSVs, a year table and a full summary. Check failed, unscored and truncated counts.
- Successful reports are reused. Partial failures are retried. Every invocation rebuilds the aggregate from all complete checkpoints of that run. Choose a new `--run` for a new sample or configuration.
- `--debug` and `--sample N --seed 42` have separate result directories. Use `--output` to separate corpus caches. Use `--observer` and `--performer` for local safetensors directories.
- `analyze --industry FILE --system both` accepts the column layout in [industries.csv](examples/industries.csv). Use report IDs like `20240601-DEMO-990001-title`. Industry adjustment is descriptive and uses the latest matching label in each selected classification.

## Documentation

Detailed guides are available in Chinese.

- [Corpus construction and scoring methods](docs/methods.md)
- [Model setup, batch processing and industry analysis](docs/usage.md)
- [Local validation and limitations](docs/validation.md)

## Sample data

[Example PDF](examples/demo.pdf) · [Source Markdown](examples/demo.md) · [Expected corpus](examples/demo_corpus.json) · [Industry labels](examples/industries.csv)

## Data and licensing

Raw corpora contain original text. Even text-free score files may expose report IDs. Keep data and outputs private unless cleared for sharing.

See [MIT](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md), [contributing](CONTRIBUTING.md) and [citation metadata](CITATION.cff).
