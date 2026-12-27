import json
import math
import sys

import pytest
import torch

from detector.methods.causal import CausalDetector, PAIRED, SCORES, compute_score
from RAIDAR import score_rewrites
from run_detector import main


def test_baselines():
    # 两个预测位置的目标概率分别为 0.25 和 0.5。
    logits = torch.tensor([[0.75, 0.25], [0.5, 0.5], [0.25, 0.75]]).log()
    ids = torch.tensor([0, 1, 0])
    assert compute_score("ppl", logits, ids) == pytest.approx(math.sqrt(8))
    assert compute_score("log-likelihood", logits, ids) == pytest.approx(-math.log(8) / 2)
    assert compute_score("rank", logits, ids) == 1.5
    assert compute_score("log-rank", logits, ids) == pytest.approx(math.log(2) / 2)
    assert compute_score("entropy", logits, ids) == pytest.approx(0.62774116)
    assert compute_score("irm", logits, ids, logits) == 0
    assert compute_score("irm", logits, ids, logits.flip(1)) == pytest.approx(-math.log(3) / 2)
    with pytest.raises(ValueError):
        compute_score("lastde", logits, ids)
    with pytest.raises(ValueError, match="多尺度熵"):
        compute_score("lastde", torch.zeros(12, 2), torch.zeros(12, dtype=torch.long))
    with pytest.raises(ValueError):
        compute_score("nts", torch.zeros_like(logits), ids)


def test_paired_and_temperature_statistics():
    # 每个位置都预测同一个二元分布，参考模型为均匀分布。
    logits = torch.tensor([[0.75, 0.25]]).log().repeat(3, 1)
    ref = torch.zeros_like(logits)
    ids = torch.tensor([0, 0, 0])
    ratio = -math.log(0.75) / (-math.log(0.75 * 0.25) / 2)
    for method in ("dna-detectllm", "binoculars"):
        assert compute_score(method, logits, ids, ref) == pytest.approx(ratio)
    assert compute_score("fast-detectgpt", logits, ids, ref) == pytest.approx(math.sqrt(2))
    assert compute_score("nts", logits, ids) == pytest.approx(1 / math.sqrt(3))
    # 单层单位注意力的熵为零，TCD 退化为等权加和。
    attention = (torch.eye(3)[None, None],)
    assert compute_score("tcd", logits, ids, ref, attention) == pytest.approx(math.sqrt(2))


def test_rewrites():
    assert score_rewrites("abc", ["abc", "ab"]).score == pytest.approx(5 / 6)
    with pytest.raises(ValueError):
        score_rewrites("abc", [])


def test_jsonl(tmp_path, monkeypatch):
    path = tmp_path / "input.jsonl"
    out = tmp_path / "out.jsonl"
    rows = [{"id": 1, "text": "你好"}, {"id": 2, "text": "你好", "rewrites": ["您好"]}]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_detector.py", "--method", "raidar",
                                     "--input", str(path), "--output", str(out)])
    main()
    first, second = map(json.loads, out.read_text(encoding="utf-8").splitlines())
    assert "error" in first and first["id"] == 1
    assert second["id"] == 2 and second["score"] == 0.5


@pytest.fixture(scope="module")
def tiny_models(tmp_path_factory):
    # 在本地构建两个共享词表的小模型，无需联网或下载权重。
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    torch.manual_seed(19)
    vocab = {chr(97 + k): k for k in range(26)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="z"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    wrapped = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="z")
    config = GPT2Config(vocab_size=26, n_positions=64, n_embd=16, n_layer=2, n_head=2,
                        initializer_range=0.2, bos_token_id=0, eos_token_id=1)
    paths = []
    for name in ("policy", "base"):
        path = tmp_path_factory.mktemp(name)
        wrapped.save_pretrained(path)
        GPT2LMHeadModel(config).save_pretrained(path)
        paths.append(str(path))
    return paths


@pytest.mark.parametrize("method", SCORES)
def test_offline_detector(tiny_models, method):
    model, reference = tiny_models
    detector = CausalDetector(method, model, reference if method in PAIRED else None)
    result = detector.detect("a b c d e f g h i j k l m n o p q r s t")
    assert result.method == method
    assert math.isfinite(result.score)
    assert result.details["num_scored_tokens"] == 19
