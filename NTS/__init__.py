"""温度敏感度的标准化评分，对应上游 TS_norm。"""


def nts(logits, targets, cold=0.7, hot=1.4):
    """输入未填充的二维预测分数和对应的一维目标词元。"""
    delta = (logits / cold).log_softmax(-1) - (logits / hot).log_softmax(-1)
    observed = delta.gather(1, targets[:, None]).mean().abs()
    p = logits.softmax(-1)
    expected = (p * delta).sum(-1)
    variance = (p * (delta - expected[:, None]).square()).sum(-1)
    scale = variance.sqrt().mean()
    if scale <= 0:
        raise ValueError("NTS 需要有变化的预测分布")
    return (observed - expected.mean()) / scale
