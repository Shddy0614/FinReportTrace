# FinReportTrace

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.8.0](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C?style=flat&logo=pytorch&logoColor=white)](configs/constraints-tested.txt)
[![Transformers 4.57.6](https://img.shields.io/badge/Transformers-4.57.6-FFD21E?style=flat)](configs/constraints-tested.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/Shddy0614/FinReportTrace/ci.yml?branch=main&style=flat&label=CI)](https://github.com/Shddy0614/FinReportTrace/actions/workflows/ci.yml)

**AI-Generated Text Detection in Chinese Brokerage Research Reports**

中文券商研报解析、四层语料构建与 AI 生成文本检测框架

[English](README_EN.md) · [快速开始](#快速开始) · [技术文档](#技术文档) · [示例数据](#示例数据)

---

FinReportTrace 从 PDF 或 Markdown 提取正文，让你从一个检测单元查回原段落和行号。你可以只使用清洗模块，也可以用同一对 Qwen 模型计算 Binoculars 和 Fast-DetectGPT 分数，按报告、年份和行业比较。

> **结果边界**　项目输出未经中文研报标定的连续分数。分数不能直接换算成 AI 写作百分比，也不能单独用来判定作者身份。两种方法共用模型和输入，不能视为独立证据。

## 快速开始

在项目根目录运行，使用 Python 3.10 及以上版本。下面的演示只用标准库，不会下载模型。

```bash
python scripts/demo.py
```

预期得到 **27 行、5 个段落、4 个检测单元，其中 2 个正文单元**。脚本会逐字段核对示例语料，并用四条明确标记为模拟的数据检查汇总和两套行业分类。最后会打印 `OK. No model weights used.`。

## 安装与使用

建议使用独立的 Python 3.10–3.12 环境。Windows 可运行 `python -m venv .venv` 和 `.venv\Scripts\Activate.ps1`，Linux 或 macOS 可运行 `python3 -m venv .venv` 和 `source .venv/bin/activate`。

### 1. 只清洗 Markdown

```bash
python -m pip install -e .
finreporttrace parse examples/demo.md
```

输出在 `runs/corpus/demo_corpus.json`。不方便使用命令行入口时，可用 `python -m finreporttrace` 替换 `finreporttrace`。

| 层 | 字段 | 你可以查到什么 |
|---|---|---|
| L1 | `raw_md_lines` | Markdown 原行、类型、章节 |
| L2 | `clean_lines` | 哪些行保留、哪些被过滤、具体原因 |
| L3 | `paragraphs` | 段落对应的原始行、摘要或正文或预测分类 |
| L4 | `detection_units` | 同章节合并、超长段落切分、源段落及字符范围 |

默认按 510 个字符分块。若需要与原研究接近的 BERT token 口径，可安装检测依赖并指定 `--counter bert`。**两种计数方式的边界可能不同**。没有可用的 BERT 词表时，显式 BERT 模式会报告错误。

### 2. 从 PDF 解析

```bash
python -m pip install -e ".[pdf]"
finreporttrace parse examples/demo.pdf --output runs/pdf-demo
```

PDF 解析调用 MinerU 的 pipeline 后端。首次使用需要模型缓存或网络。已有 MinerU 输出时，直接指向 Markdown 目录即可，不要求保留 PDF。

```bash
finreporttrace parse data/mineru_output --filter-only --workers 4
```

### 3. 真实模型评分

```bash
python -m pip install -e ".[detect]"
finreporttrace download
finreporttrace detect runs/corpus --method both --offline
finreporttrace analyze
```

默认模型为 `Qwen/Qwen2.5-7B` 与 `Qwen/Qwen2.5-7B-Instruct`，首次下载需要数十 GB 空间。无需提前下载时，可直接运行不带 `--offline` 的 `detect`。PDF 直接评分需同时安装 `.[pdf,detect]`。

```bash
finreporttrace detect examples/demo.pdf --method both --counter bert --output runs/pdf-demo-bert
finreporttrace analyze --output runs/pdf-demo-bert
```

只对 `body` 单元评分。CPU 使用 FP32，两个 7B 模型会同时占用大量内存。CUDA 默认分时驻留，速度会受主机与显卡传输影响。显卡容量足够时可选择 `--placement resident`。详见[运行配置和故障排查](docs/usage.md)。

### 4. 读取结果

```text
runs/
├── corpus/                         四层语料，包含原文
├── mineru/                         PDF 的 Markdown 缓存
└── results/default/both/
    ├── run.json                    方法、模型版本、设备和分块参数
    ├── <报告名>_scores.json        检测单元 ID、分数、失败记录
    ├── _scores.csv                 单元级结果
    ├── _reports.csv                每份报告的单元均值
    ├── _years.csv                  按年份分别统计单元均值与报告均值
    └── _summary.json               样本数、截断、失败、相关系数
```

| 指标 | 方向 | 可用范围 |
|---|---|---|
| `bino_score` | 越低越偏向模型生成特征 | 固定模型对及清洗口径后比较 |
| `crit` | 越高越偏向模型生成特征 | 同上，不输出未经标定的概率 |

默认续跑，单篇补算也会从本次实验全部成功的 JSON 重建统计表。失败报告会记录错误并在下次重试。调试和抽样结果单独存放。更换样本集时请使用新的 `--run`，避免和旧样本合并。

## 技术文档

- [分块与评分方法](docs/methods.md) · 追溯原文、核对评分公式和统计口径
- [操作指南](docs/usage.md) · 准备模型、批量处理、断点续跑和行业分析
- [本地验证记录](docs/validation.md) · 查看已测试的环境与验证范围

## 示例数据

[示例研报 PDF](examples/demo.pdf) · [Markdown 原文](examples/demo.md) · [四层语料 JSON](examples/demo_corpus.json) · [行业分类 CSV](examples/industries.csv)

## 数据与许可

示例公司、文本、行业和演示分数均为虚构。仓库不含真实券商研报、受限数据源、研究打分明细和模型权重。请将自己的输入放在 `data/`，输出保留在 `runs/`。语料和缓存包含原文，即使评分文件也可能在文件名中保留公司与日期，分享前请复核范围。

本项目自有代码和示例采用 [MIT](LICENSE)。[第三方声明](THIRD_PARTY_NOTICES.md) 列出了两种方法的原始论文、上游许可证与依赖边界。引用和贡献见 [CITATION.cff](CITATION.cff) 与 [CONTRIBUTING.md](CONTRIBUTING.md)。

[更新记录](CHANGELOG.md)
