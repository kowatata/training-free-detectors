"""DNA-DetectLLM 的解析评分。"""


def dna_detectllm(observed_log_probs, performer_log_probs, cross_entropy):
    """真实序列与逐位最优修复序列各占一半权重。"""
    repaired = performer_log_probs[:-1].amax(dim=-1)
    combined_loss = -(observed_log_probs + repaired).mean() / 2
    if cross_entropy <= 0:
        raise ValueError("观察模型与执行模型之间的交叉熵必须大于零")
    return combined_loss / cross_entropy
