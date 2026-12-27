"""基于注意力熵的词元依赖权重与 Fast-DetectGPT 解析统计量。"""

import torch


def contextual_weights(attentions, temperature=0.7):
    """输入各层注意力，形状为 [1, 头数, 序列长度, 序列长度]，无填充。"""
    if not attentions or any(layer is None for layer in attentions):
        raise ValueError("TCD 需要返回每层注意力，请使用支持 eager 注意力的模型")
    entropy = []
    for layer in attentions:
        p = layer[0].float()
        entropy.append(-torch.special.xlogy(p, p).sum(-1).mean(0))
    layers = torch.stack(entropy)
    later = layers[(len(layers) + 1) // 2:] if len(layers) > 1 else layers
    selected = later[later.mean(1) < layers.mean()]
    if len(selected) == 0:
        selected = later
    return (-selected.mean(0)[1:] / temperature).softmax(0)


def discrepancy(observed, log_probs, reference_probs, weights=None):
    """各位置独立采样时，加权和的方差使用权重的平方。"""
    expected = (reference_probs * log_probs).sum(-1)
    variance = (reference_probs * (log_probs - expected[:, None]).square()).sum(-1)
    residual = observed - expected
    if weights is not None:
        residual = residual * weights
        variance = variance * weights.square()
    scale = variance.sum().sqrt()
    if scale <= 0:
        raise ValueError("采样方差为零，无法计算标准化分数")
    return residual.sum() / scale
