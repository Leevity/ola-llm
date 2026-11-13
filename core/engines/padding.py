"""batch padding 策略：``fixed``（对齐上游）与 ``bucket``（按批内最长）。

纯 Python，不 import torch，便于在无 GPU 的环境里单测；runner 只负责把这里算出的
宽度变成张量。``labels`` 的填充值是 ``-100``，不参与 loss。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

PAD_LABEL = -100
STRATEGIES = ("fixed", "bucket")

# bucket 的宽度对齐：不凑整的话每个 batch 都是新形状，CUDA 缓存分配器无法复用，
# 预留显存反而比 fixed 更高（实测 12104MB vs 8548MB）。
BUCKET_MULTIPLE = 64

Sample = tuple[Sequence[int], Sequence[int]]


def batch_width(
    lengths: Sequence[int], strategy: str, max_length: int, multiple: int = 1
) -> int:
    """这一批该 pad 到的宽度。

    ``fixed`` 恒为 ``max_length``（与上游 ``SFTDataset`` 一致：每条样本都 pad 到上限）；
    ``bucket`` 取批内最长再向上对齐到 ``multiple``，但不超过 ``max_length``。
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"未知的 pad_strategy: {strategy}")
    if max_length <= 0:
        raise ValueError("max_length 必须为正")
    if multiple <= 0:
        raise ValueError("multiple 必须为正")
    if not lengths:
        return 0
    longest = min(max(int(n) for n in lengths), max_length)
    if strategy == "fixed":
        return max_length
    step = max(1, multiple)
    aligned = min(math.ceil(longest / step) * step, max_length)
    return max(aligned, 1)


def pad_sample(
    ids: Sequence[int], labels: Sequence[int], width: int, pad_id: int
) -> tuple[list[int], list[int]]:
    """把单条样本补到 ``width`` 或截到 ``width``；labels 补 ``-100``。"""
    token_ids = list(ids)[:width]
    targets = list(labels)[:width]
    gap = width - len(token_ids)
    if gap <= 0:
        return token_ids, targets
    return token_ids + [pad_id] * gap, targets + [PAD_LABEL] * gap


def pad_batch(
    samples: Sequence[Sample],
    strategy: str,
    max_length: int,
    pad_id: int,
    multiple: int = 1,
) -> tuple[list[list[int]], list[list[int]]]:
    """按策略把一整个 batch 补齐，返回 ``(input_ids, labels)``。"""
    width = batch_width([len(ids) for ids, _ in samples], strategy, max_length, multiple)
    rows_ids: list[list[int]] = []
    rows_labels: list[list[int]] = []
    for ids, labels in samples:
        row_ids, row_labels = pad_sample(ids, labels, width, pad_id)
        rows_ids.append(row_ids)
        rows_labels.append(row_labels)
    return rows_ids, rows_labels


def group_batches(indices: Sequence[int], lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    """按长度升序重新分组：同一批样本长度接近，bucket 才不会退化成 fixed。

    ``indices`` 是这一步要用的样本下标（可以是打乱后的），返回的批次仍是这些下标的一个划分。
    """
    if batch_size <= 0:
        raise ValueError("batch_size 必须为正")
    ordered = sorted(indices, key=lambda i: (lengths[i], i))
    return [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
