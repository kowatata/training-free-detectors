"""用同一个因果语言模型接口提供免训练原始分数。"""

import math

from ..base import DetectionResult

# 每个分数的名称、以及数值越大是否越倾向于机器生成。
SCORES = {
    "log-likelihood": ("mean_log_likelihood", True),
    "ppl": ("perplexity", False),
    "rank": ("mean_rank", False),
    "log-rank": ("mean_log_rank", False),
    "entropy": ("mean_entropy", False),
    "fast-detectgpt": ("sampling_discrepancy", True),
    "binoculars": ("binoculars_ratio", False),
    "dna-detectllm": ("repair_ratio", False),
    "lastde": ("lastde", True),
    "irm": ("implicit_reward", True),
    "nts": ("normalized_temperature_sensitivity", True),
    "tcd": ("tcd_fast_detectgpt", True),
}
PAIRED = {"irm", "binoculars", "dna-detectllm"}
OPTIONAL_REFERENCE = {"fast-detectgpt", "tcd"}


def compute_score(method, logits, ids, reference=None, attentions=None):
    """输入单条无填充序列的完整 logits，按下一词元对齐。"""
    import torch

    if ids.numel() < 2:
        raise ValueError("至少需要两个词元")
    targets = ids[1:]
    predictions = logits[:-1]
    if method in ("rank", "log-rank"):
        ranks = 1 + (predictions > predictions.gather(1, targets[:, None])).sum(-1)
        return ranks.float().mean() if method == "rank" else ranks.float().log().mean()
    if method == "nts":
        from NTS import nts
        return nts(predictions, targets)

    log_p = logits.log_softmax(-1)
    observed = log_p[:-1].gather(1, targets[:, None]).flatten()
    if method == "log-likelihood":
        return observed.mean()
    if method == "ppl":
        return (-observed.mean()).exp()
    if method == "entropy":
        return -(log_p[:-1].exp() * log_p[:-1]).sum(-1).mean()
    if method == "lastde":
        from Lastde import lastde
        return lastde(observed)

    if method in PAIRED and reference is None:
        raise ValueError("该方法需要指定 --reference-model")
    if reference is not None and reference.shape != logits.shape:
        raise ValueError("两个模型的输出形状不一致")
    if method == "irm":
        from IRM import implicit_reward
        base = reference[:-1].log_softmax(-1).gather(1, targets[:, None])
        return implicit_reward(observed, base.flatten())

    # 双模型交叉熵包括末位置，真实后继词元损失只计算前 n-1 个位置。
    ref_probs = log_p.exp() if reference is None else reference.softmax(-1)
    if method in ("dna-detectllm", "binoculars"):
        from DNA_DetectLLM import dna_detectllm
        cross_entropy = -(ref_probs * log_p).sum(-1).mean()
        if method == "binoculars":
            return -observed.mean() / cross_entropy
        return dna_detectllm(observed, log_p, cross_entropy)
    if method in OPTIONAL_REFERENCE:
        from TCD import contextual_weights, discrepancy
        weights = contextual_weights(attentions) if method == "tcd" else None
        return discrepancy(observed, log_p[:-1], ref_probs[:-1], weights)
    raise ValueError(f"未知方法 {method}")


class CausalDetector:
    def __init__(self, method, model, reference_model=None, device="cpu", max_length=512):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.method = method
        self.device = device
        self.max_length = max_length
        self.model_name = model
        self.reference_name = reference_model
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.reference = None
        if reference_model and reference_model != model:
            other = AutoTokenizer.from_pretrained(reference_model)
            if self.tokenizer.get_vocab() != other.get_vocab():
                raise ValueError("请使用共享词表的两个模型")
            self.reference = AutoModelForCausalLM.from_pretrained(reference_model).eval().to(device)
        options = {"attn_implementation": "eager"} if method == "tcd" else {}
        self.model = AutoModelForCausalLM.from_pretrained(model, **options).eval().to(device)

    def detect(self, text):
        import torch

        if not isinstance(text, str) or not text.strip():
            raise ValueError("原文不能为空")
        ids = self.tokenizer.encode(text, return_tensors="pt", truncation=True,
                                    max_length=self.max_length).to(self.device)
        if ids.size(1) < 2:
            raise ValueError("至少需要两个词元")
        with torch.inference_mode():
            output = self.model(ids, use_cache=False, output_attentions=self.method == "tcd")
            logits = output.logits[0].float()
            reference = None
            if self.reference is not None:
                reference = self.reference(ids, use_cache=False).logits[0].float()
            elif self.reference_name:
                reference = logits
            score = float(compute_score(self.method, logits, ids[0], reference, output.attentions))
        if not math.isfinite(score):
            raise ValueError("评分不是有限值，请检查模型和输入")
        label, higher = SCORES[self.method]
        details = {"num_scored_tokens": ids.size(1) - 1}
        if self.reference_name:
            details["reference_model"] = self.reference_name
        return DetectionResult(self.method, self.model_name, score, label, higher, details)
