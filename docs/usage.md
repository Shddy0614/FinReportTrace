# 运行与复现

## 模型准备

```bash
finreporttrace download --target pair
finreporttrace download --target bert
finreporttrace download --target mineru
```

`--target all` 串行准备三者，要求安装 `.[pdf,detect]`。配对模型与 BERT 共用 Hugging Face 默认缓存，也可在运行之前设置 `HF_HOME`。MinerU 下载使用自身命令行工具与模型配置。离线模式仅使用已有缓存，若 MinerU 已配置 `MINERU_MODEL_SOURCE=local` 会保留本地配置。首次联网请确保没有在外部设置强制离线变量。`download --offline` 仅检查模型目录和权重分片，实际评分还需要有效的 tokenizer。

## 单机运行

```bash
finreporttrace parse data/reports --output runs/study --counter bert
finreporttrace detect runs/study/corpus --output runs/study --run panel --device auto
finreporttrace detect runs/study/corpus --output runs/study --run panel --device auto --resume
finreporttrace analyze --output runs/study --run panel
```

输入支持单文件和递归目录。每个报告的文件名去掉扩展名后须唯一。PDF、Markdown 和 corpus 请分目录存放。旧项目的四层 `*_corpus.json` 可直接作为 `detect` 输入，建议放在单独的实验目录内。模型输入总是来自 L4。已有语料不会因为 `detect` 中传入新的清洗选项而重新分块，需要先用原始输入重新 `parse`。

- `--method binoculars`、`--method fast-detect-gpt` 或 `--method both`。调用 `analyze` 时选择相同的方法。
- `--device cpu` 不指定任何显卡。两套 FP32 权重合计约需 60 GB 内存，另需运行时空间。`--device cuda` 需要支持 CUDA 的 PyTorch。默认 `--placement staged` 将两套 FP16 模型置于主机内存，每个单元按顺序移入、移出显卡，显存仍须容纳一套权重、激活和两份 logits。`resident` 同时加载两个模型。上述为资源估算，未实测 7B 峰值。
- 可通过 `--observer` 与 `--performer` 指向本地 safetensors 目录。远程模型建议用 `--observer-revision` 和 `--performer-revision` 固定提交。更换本地权重时请使用新实验名。
- `--debug` 只选排序后的前三份，结果目录后缀为 `-debug`。`--sample 100 --seed 42` 后缀为 `-sample-100-42`。抽样前请固定输入清单，同样的参数在不同样本全集上可能选出不同文档。
- `--output` 隔离所有输入缓存、语料与结果。`--run` 只隔离统计实验。单篇补跑会保留同一次实验的其他成功结果。移除输入文件不会自动移除旧检查点。需要全新样本时请指定新实验名。
- `--rebuild` 重建所选源文件的语料及本次所选评分。运行配置变化时请换实验名。避免两个进程同时写同一个实验目录。
- 成功返回 0。缺少输入、无可评分正文、加载失败、评分不完整等返回非零。部分失败的报告不计入汇总，再次运行会重试整份报告。`no_body` 单独列出。`analyze` 可在不加载模型的情况下重建已完成报告的统计。

## 行业分类与掩码

```bash
finreporttrace analyze --output runs/study --run panel --industry data/industries.csv --system both
```

参考 [CSV 样例](../examples/industries.csv)，采用 UTF-8 编码和 ISO 日期。文件名形如 `20240601-DEMO-990001-sample.pdf`。按报告 ID 前四位取年份，按独立的六位数字取股票代码。`csrc` 选 P0207，`sw` 按 P0218、P0211、P0203 优先级选取，各版本内采用最新日期。`both` 要求两套分类都存在。输出两个体系独立的匹配明细和统计，未匹配记录不参与行业计算。最新分类可能引入前视偏差，不应直接当作报告当年的历史行业归属。

`parse --mask data/mask.json` 可读取形如 `{"990001":["青屿智造"]}` 的词表，或含“股票代码”和“高置信替换词表”的记录数组。只替换 L3/L4 正文中的指定词和股票代码。原始行、标题、路径及其他标识仍需人工核查。

## 从旧项目迁移

无需移动旧语料或实验数据。在新项目里使用 `--output` 指向新位置即可。逐篇结果格式已调整，旧评分 JSON 不能和新实验直接混合。新版取消了旧的英文分类阈值和占位概率，超长段落改为保留尾部，旧分数与新分数可能不同。
