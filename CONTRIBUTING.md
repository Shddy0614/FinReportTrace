# 参与开发

建议在独立环境中使用 Python 3.10–3.12。基础测试和离线演示无需模型。

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/demo.py
```

安装 `.[detect]` 后会额外运行随机微型 Qwen 的 CPU 测试和双精度参考公式测试。安装 `.[dev]` 后可以用 `python scripts/make_demo_pdf.py` 重新排版虚构研报，用 `python -m build` 构建发行包。

提交时请附最小复现和回归测试。修改语料结构时请同步更新示例和字段说明。不要上传真实报告、模型、私有配置、输出目录或含敏感文字的日志。Git 忽略规则只是辅助检查，提交前还应检查文件清单与实际内容。

## Lightweight container

```bash
docker build -t finreporttrace .
docker run --rm finreporttrace
```

默认镜像只安装基础依赖并运行离线示例。可用 `docker run --rm finreporttrace finreporttrace --help` 检查命令行。模型和 MinerU 不包含在这个镜像中。
