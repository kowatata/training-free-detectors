# Training-free text detectors

这里收录 17 种生成文本检测方法，以及 Log-Likelihood、PPL、Log-Rank、Entropy 和 Rank 五个基础指标。可从下表直接查看源码。带有命令名的方法还可以用 [run_detector.py](run_detector.py) 对单条文本或 JSONL 文件评分。

## 方法索引

| 年份 | 方法与源码 | 统一入口 `--method` | 收录范围 |
| --- | --- | --- | --- |
| 2019 | [GLTR](GLTR/) | `gltr` | 原有项目，连接本地 GLTR 服务 |
| 2023 | [DetectGPT](DetectGPT/run.py) | — | 作者源码，扰动与概率曲率 |
| 2023 | [DetectLLM](DetectLLM/) | `detectllm` | 原有项目，统一入口使用 LRR |
| 2023 | [PHD](PHD/IntrinsicDim.py) | `phd` | 原有项目，内在维度估计 |
| 2024 | [FourierGPT](FourierGPT/) | — | 原有项目，免训练部分见[成对比较](FourierGPT/notebooks/classifier_pairwise.ipynb) |
| 2024 | [Fast-DetectGPT](Fast-DetectGPT/scripts/fast_detect_gpt.py) | `fast-detectgpt` | 作者源码，统一入口使用解析统计量 |
| 2024 | [Binoculars](Binoculars/binoculars/detector.py) | `binoculars` | 作者源码，统一入口输出双模型比值 |
| 2024 | [TOCSIN](TOCSIN/TOCSIN.py) | — | 作者源码，词元内聚性 |
| 2024 | [RAIDAR](RAIDAR/__init__.py) | `raidar` | 独立改写相似度基线，需提供改写文本 |
| 2024 | [DNA-GPT](DNA-GPT/DNA-GPT-dist.py) | — | 作者源码，续写与 n-gram 重叠 |
| 2025 | [DNA-DetectLLM](DNA_DetectLLM/__init__.py) | `dna-detectllm` | 独立实现，使用逐位置最优修复 |
| 2025 | [Lastde](Lastde/__init__.py) | `lastde` | 独立实现，使用开源模型配置，未包含 Lastde++ |
| 2025 | [Glimpse](Glimpse/) | — | 作者源码，从 API 的部分概率估计分布 |
| 2025 | [IRM](IRM/__init__.py) | `irm` | 独立实现，指令模型与基座模型的平均对数似然差 |
| 2026 | [NTS](NTS/__init__.py) | `nts` | 独立实现，使用 TS_norm，温度为 0.7 和 1.4 |
| 2026 | [TCD](TCD/__init__.py) | `tcd` | 独立实现，采用 TCD 加权的 Fast-DetectGPT |
| 2026 | [Exons-Detect](Exons-Detect/) | — | 作者源码，含 [CLI](Exons-Detect/src/exons_detect/cli.py) 和测试 |

各项目的原始版本、许可证、选取范围和作者代码下载方式见 [UPSTREAM.md](UPSTREAM.md)。表中标“—”的项目使用各自目录下的说明和运行环境。部分上游实验需要单独准备权重、数据集或 API 权限，旧版 API 示例可能需要调整。上游项目中还保留了用于比较的监督式实验。

## 快速开始

只用 Python 标准库即可运行以下示例。RAIDAR 入口读取已有改写，计算原文与各次改写的归一化字符编辑相似度并取平均。它不调用外部服务，也不训练原项目中的分类器。

```bash
python run_detector.py --method raidar --input examples/rewrites.jsonl
python run_detector.py --method raidar --text "风吹开了窗。" --rewrite "窗被风吹开了。"
```

在独立的 Python 3.10+ 环境安装[评分依赖](requirements-scoring.txt)后，可运行因果语言模型评分。首次运行需能下载相应模型，也可以把模型名换成本地目录。

```bash
python -m pip install -r requirements-scoring.txt
python run_detector.py --method ppl --input examples/input.jsonl --output outputs/ppl.jsonl
python run_detector.py --method fast-detectgpt --model gpt2 --input examples/input.jsonl
python run_detector.py --method irm --model Qwen/Qwen2.5-0.5B-Instruct --reference-model Qwen/Qwen2.5-0.5B --input examples/input.jsonl
```

- [基础指标实现](detector/methods/causal.py)支持 `log-likelihood`、`ppl`、`rank`、`log-rank`、`entropy`。使用自然对数和从 1 开始的排名，同分词元并列。PPL 为平均负对数似然的指数。
- `irm`、`binoculars` 和 `dna-detectllm` 需要共享词表的两个模型。用 `--model` 指定指令模型，用 `--reference-model` 指定对应基座模型。上面的 Qwen 组合用于演示参数。
- `fast-detectgpt` 和 `tcd` 可以另外指定采样模型 `--reference-model`，默认使用评分模型本身。TCD 要求模型支持返回逐层注意力，显存占用随长度增长。
- 上述语言模型默认在 CPU 上运行，最多读取 512 个词元，可用 `--device cuda:0`、`--max-length` 调整。Lastde 至少需要 8 个可评分的后继词元，多尺度熵相同时会返回错误。
- 统一入口按行读取 UTF-8 JSON，每行含 `text` 和可选的 `id`。RAIDAR 另需 `rewrites` 字符串列表，见[输入示例](examples/rewrites.jsonl)。逐条评分失败时，输出保留 `id` 和 `error`。

分数是方法各自的原始统计量。`higher_is_more_ai` 表示该方法预期的分数方向。不同模型、语种和长度下的阈值需要单独验证，分数不代表作者身份或生成概率。

## 原有三个接口

```bash
python run_detector.py --method gltr --input examples/input.jsonl --output outputs/gltr.jsonl
python run_detector.py --method detectllm --input examples/input.jsonl --output outputs/detectllm.jsonl
python run_detector.py --method phd --input examples/input.jsonl --output outputs/phd.jsonl
```

请先按 [detector/config.json](detector/config.json) 启动 GLTR 服务。DetectLLM 和 PHD 的适配器使用各自目录内的独立 Python 环境，模型、缓存和设备沿用该配置，模型名也可通过 `--model` 覆盖。

## 离线测试

安装评分依赖和 pytest 后运行 `python -m pytest -q tests`。测试使用本地构造的小模型检验接口与计算，不下载模型，也不衡量检测准确率。
