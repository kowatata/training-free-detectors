"""RAIDAR 的免训练变体，只使用原文和改写文本，不拟合分类器。"""

from statistics import mean

from detector.base import DetectionResult


def similarity(left, right):
    """按字符计算归一化 Levenshtein 相似度，空间复杂度为较短文本的长度。"""
    if len(right) > len(left):
        left, right = right, left
    if left == right:
        return 1.0
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        row = [i]
        for j, b in enumerate(right, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (a != b)))
        previous = row
    return 1.0 - previous[-1] / len(left)


def score_rewrites(text, rewrites):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("原文不能为空")
    if not isinstance(rewrites, list) or not rewrites or any(
        not isinstance(s, str) or not s.strip() for s in rewrites
    ):
        raise ValueError("请在 rewrites 字段提供至少一条非空改写文本")
    scores = [similarity(text, s) for s in rewrites]
    return DetectionResult("raidar", "provided_rewrites", mean(scores),
                           "mean_edit_similarity", True, {"similarities": scores})
