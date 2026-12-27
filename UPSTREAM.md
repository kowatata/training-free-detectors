# Upstream sources

The following directories contain vendored source code, rather than Git submodules.
Local compatibility changes may be present. Keep the upstream license and citation
information when redistributing these sources.

| Directory | Upstream repository | Original imported commit |
| --- | --- | --- |
| GLTR | https://github.com/HendrikStrobelt/detecting-fake-text | fdf7de9396d12156e52d751c36d35ca48d1c1b9a |
| DetectLLM | https://github.com/mbzuai-nlp/DetectLLM | 1db7935ae8c6f68cb3ed36f97c207e14b622366d |
| PHD | https://github.com/ArGintum/GPTID | 8c8759ef94c8769e2f40f3e507f270e4c948a562 |

Conda environments, downloaded model caches and local datasets are not included.

## 新增作者源码

以下目录是普通 Git 文件夹。保留 Python 源码、启动脚本、依赖清单、项目说明和许可证，以及部分展示图片。未导入模型、评测数据、实验结果、笔记本和缓存。可从固定版本链接查看完整项目。

| 目录 | 上游及导入版本 | 许可证 |
| --- | --- | --- |
| [Binoculars](Binoculars/) | [ahans30/Binoculars @ c8ae2f90d](https://github.com/ahans30/Binoculars/tree/c8ae2f90d50ee696418bc71d8d9e5020e5f9d7b8) | [BSD-3-Clause](Binoculars/LICENSE.md) |
| [DetectGPT](DetectGPT/) | [eric-mitchell/detect-gpt @ 447d2ce81](https://github.com/eric-mitchell/detect-gpt/tree/447d2ce8177004203f42d1da87d7f93a2e31ad52) | [MIT](DetectGPT/LICENSE) |
| [DNA-GPT](DNA-GPT/) | [Xianjun-Yang/DNA-GPT @ 4130c939f](https://github.com/Xianjun-Yang/DNA-GPT/tree/4130c939f1e302c8bf6fd0c9fea0d939a46fdd40) | [MIT](DNA-GPT/LICENSE) |
| [Exons-Detect](Exons-Detect/) | [Xiaoweizhu57/Exons-Detect @ 239862c0a](https://github.com/Xiaoweizhu57/Exons-Detect/tree/239862c0a9bb580b7cf883b5efdfab1570bb0e8f) | [Apache-2.0](Exons-Detect/LICENSE) |
| [Fast-DetectGPT](Fast-DetectGPT/) | [baoguangsheng/fast-detect-gpt @ 971b05202](https://github.com/baoguangsheng/fast-detect-gpt/tree/971b05202bac2bb504d60c0ac0812fea7a8f7c82) | [MIT](Fast-DetectGPT/LICENSE) |
| [Glimpse](Glimpse/) | [baoguangsheng/glimpse @ 2bf1e72c0](https://github.com/baoguangsheng/glimpse/tree/2bf1e72c0cc3cb10f2848e398a4aa07903e0bf65) | [MIT](Glimpse/LICENSE) |
| [TOCSIN](TOCSIN/) | [Shixuan-Ma/TOCSIN @ 643d99bc2](https://github.com/Shixuan-Ma/TOCSIN/tree/643d99bc2770064b91005c42886e2580ed6d7498) | [MIT](TOCSIN/LICENSE) |

本地修改包括关闭 Binoculars 和 DNA-GPT 演示的默认公网分享，恢复 DNA-GPT 演示的 HTTPS 证书校验并从环境变量读取初始 OpenAI 密钥。统一命令中的 Fast-DetectGPT 和 Binoculars 评分在 [causal.py](detector/methods/causal.py) 中独立计算，未经作者阈值校准。

原有 [FourierGPT](FourierGPT/) 对应 [CLCS-SUSTech/FourierGPT](https://github.com/CLCS-SUSTech/FourierGPT)，本仓库在 `273b766` 导入，未确认原始上游提交。参见[项目许可](FourierGPT/LICENSE)。

## 独立实现与原始实验

下表各目录提供本仓库编写的评分代码。核对时，DNA-DetectLLM 的说明限定学术研究用途，其余几个所列版本未找到明确的再分发许可。作者项目可按需另行获取，使用时请遵循对应条款并引用原论文。

| 评分代码 | 作者发布版本 | 对照入口 |
| --- | --- | --- |
| [RAIDAR](RAIDAR/) | [cvlab-columbia/RaidarLLMDetect @ 6bd975207](https://github.com/cvlab-columbia/RaidarLLMDetect/tree/6bd9752078d480ba4ed6b87d82c205942ec1e867) | [Yelp/detect_yelp_inv.py](https://github.com/cvlab-columbia/RaidarLLMDetect/blob/6bd9752078d480ba4ed6b87d82c205942ec1e867/Yelp/detect_yelp_inv.py) |
| [DNA-DetectLLM](DNA_DetectLLM/) | [Xiaoweizhu57/DNA-DetectLLM @ b387375ba](https://github.com/Xiaoweizhu57/DNA-DetectLLM/tree/b387375bae0a62cba16c786c612670691e6847e7) | [DNA-DetectLLM/dna_detectllm/detector.py](https://github.com/Xiaoweizhu57/DNA-DetectLLM/blob/b387375bae0a62cba16c786c612670691e6847e7/DNA-DetectLLM/dna_detectllm/detector.py) |
| [Lastde](Lastde/) | [TrustMedia-zju/Lastde_Detector @ ead6939e0](https://github.com/TrustMedia-zju/Lastde_Detector/tree/ead6939e0e9382f9ce5aa1b33b936ee6c4e0605d) | [py_scripts/baselines/scoring_methods/based_scoring_baselines.py](https://github.com/TrustMedia-zju/Lastde_Detector/blob/ead6939e0e9382f9ce5aa1b33b936ee6c4e0605d/py_scripts/baselines/scoring_methods/based_scoring_baselines.py) |
| [NTS](NTS/) | [Shixuan-Ma/NTS @ 0ddf18ef5](https://github.com/Shixuan-Ma/NTS/tree/0ddf18ef50f352c9c996d9fe68c9895da34914ca) | [TeSeN/detector.py](https://github.com/Shixuan-Ma/NTS/blob/0ddf18ef50f352c9c996d9fe68c9895da34914ca/TeSeN/detector.py) |
| [TCD](TCD/) | [RecursionM/TCD @ 8650a0fbc](https://github.com/RecursionM/TCD/tree/8650a0fbcd9d838407c2d3c9d1736777f880c735) | [code/detectors/eval_fast_det_gpt_tcd.py](https://github.com/RecursionM/TCD/blob/8650a0fbcd9d838407c2d3c9d1736777f880c735/code/detectors/eval_fast_det_gpt_tcd.py) |
| [IRM](IRM/) | [NeurIPS 2025 论文及补充材料](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f50258b34f1c5080e43281e05050034e-Abstract-Conference.html) | [补充包](https://proceedings.neurips.cc/paper_files/paper/2025/file/f50258b34f1c5080e43281e05050034e-Supplemental-Conference.zip) 中的 `python/double_models.py` |

在仓库根目录运行以下命令。脚本通过 Git 获取固定提交，用 SHA-256 校验 IRM 的原始 ZIP，保存在 Git 忽略的 `originals/` 目录中。脚本不执行下载的代码，已有同名目录或文件将跳过。完整项目可能含数据和历史结果。

```bash
python fetch_originals.py Lastde TCD IRM
python fetch_originals.py all
```

RAIDAR 原始实验含多类特征和训练分类器，本仓库仅提供可单独使用的编辑相似度变体。Lastde、NTS 和 TCD 各选择一种配置，具体见[方法索引](README.md)。不同配置与原论文结果不能直接比较。
