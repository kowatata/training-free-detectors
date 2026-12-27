"""Lastde 的单文本评分，采用开源模型实验的默认参数。"""

import math

import torch
import torch.nn.functional as F


def lastde(log_probs):
    """输入一维的真实后继词元对数概率，返回似然与多尺度离散熵标准差的比值。"""
    n = log_probs.numel()
    if n < 8:
        raise ValueError("Lastde 至少需要 8 个可评分的词元")
    bins = 10 * n
    entropies = []
    for scale in range(1, 6):
        smooth = log_probs.unfold(0, scale, 1).mean(-1)
        triples = smooth.unfold(0, 3, 1)
        cosine = F.cosine_similarity(triples[1:], triples[:-1], dim=-1)
        counts = torch.histc(cosine.clamp(-1, 1).float(), bins=bins, min=-1, max=1)
        p = counts[counts > 0] / counts.sum()
        entropies.append(-(p * p.log()).sum() / math.log(bins))
    spread = torch.stack(entropies).std()
    if spread <= 0:
        raise ValueError("Lastde 的多尺度熵没有变化，无法计算比值")
    return log_probs.mean() / spread
