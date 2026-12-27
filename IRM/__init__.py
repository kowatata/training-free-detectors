"""IRM 论文公式 5，采用单位比例系数。"""


def implicit_reward(policy_log_probs, base_log_probs):
    """两个模型必须在相同上下文中预测相同的词元。"""
    if policy_log_probs.shape != base_log_probs.shape:
        raise ValueError("两个模型的词元序列长度不一致")
    return (policy_log_probs - base_log_probs).mean()
