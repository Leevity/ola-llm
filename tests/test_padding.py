"""padding 策略的纯函数测试：不加载 torch / transformers。"""

from __future__ import annotations

import pytest

from core.engines import padding


def test_fixed_always_pads_to_max_length():
    assert padding.batch_width([10, 20, 30], "fixed", 128) == 128
    assert padding.batch_width([128], "fixed", 128) == 128


def test_bucket_uses_longest_in_batch():
    assert padding.batch_width([10, 20, 30], "bucket", 128) == 30
    assert padding.batch_width([120, 130, 5], "bucket", 128) == 128  # 不超过上限


def test_bucket_aligns_width_to_multiple():
    # 对齐到 64 的倍数：形状种类有限，CUDA 分配器才能复用同一块显存
    assert padding.batch_width([10, 20], "bucket", 4096, 64) == 64
    assert padding.batch_width([65], "bucket", 4096, 64) == 128
    assert padding.batch_width([2500], "bucket", 4096, 64) == 2560
    assert padding.batch_width([4090], "bucket", 4096, 64) == 4096  # 对齐后不越过上限
    assert padding.batch_width([2500], "fixed", 4096, 64) == 4096  # fixed 不受 multiple 影响


def test_empty_batch_has_zero_width():
    assert padding.batch_width([], "fixed", 128) == 0
    assert padding.batch_width([], "bucket", 128) == 0


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        padding.batch_width([1], "auto", 8)
    with pytest.raises(ValueError):
        padding.batch_width([1], "fixed", 0)


def test_pad_sample_fills_ids_and_masks_labels():
    ids, labels = padding.pad_sample([1, 2, 3], [1, 2, 3], 5, pad_id=0)
    assert ids == [1, 2, 3, 0, 0]
    assert labels == [1, 2, 3, padding.PAD_LABEL, padding.PAD_LABEL]


def test_pad_sample_truncates_to_width():
    ids, labels = padding.pad_sample([1, 2, 3, 4], [1, 2, 3, 4], 2, pad_id=0)
    assert ids == [1, 2]
    assert labels == [1, 2]


def test_pad_batch_respects_strategy():
    samples = [([1, 2], [1, 2]), ([3], [-100])]

    ids, labels = padding.pad_batch(samples, "bucket", 16, pad_id=9)
    assert ids == [[1, 2], [3, 9]]
    assert labels == [[1, 2], [-100, padding.PAD_LABEL]]

    ids, labels = padding.pad_batch(samples, "bucket", 16, pad_id=9, multiple=4)
    assert ids == [[1, 2, 9, 9], [3, 9, 9, 9]]
    assert labels[0] == [1, 2, padding.PAD_LABEL, padding.PAD_LABEL]

    ids, labels = padding.pad_batch(samples, "fixed", 4, pad_id=9)
    assert all(len(row) == 4 for row in ids)
    assert ids[1] == [3, 9, 9, 9]
    assert labels[1] == [-100] + [padding.PAD_LABEL] * 3


def test_group_batches_keeps_every_index_and_packs_by_length():
    lengths = [50, 5, 40, 6, 45, 7]
    batches = padding.group_batches(range(6), lengths, 3)

    assert sorted(i for batch in batches for i in batch) == list(range(6))
    assert [len(batch) for batch in batches] == [3, 3]
    # 前两批各自都在相近长度区间内，bucket 的宽度差距有限
    for batch in batches:
        widths = [lengths[i] for i in batch]
        assert max(widths) - min(widths) <= 10


def test_group_batches_rejects_bad_batch_size():
    with pytest.raises(ValueError):
        padding.group_batches([0], [1], 0)


def test_label_span_matches_upstream_sft_dataset():
    """bucket 分支复用了上游 ``generate_labels``，这里确认它与 ``label_span`` 逐 token 相等。

    需要 torch + datasets + 真 tokenizer，缺任何一样就跳过（CI 上没有 minimind 仓库）。
    """
    import os
    import sys
    from pathlib import Path

    from core import paths

    repo = Path(os.environ.get("MINIMIND_STUDIO_REPO") or (paths.REPO_ROOT.parent / "minimind"))
    if not (repo / "model" / "tokenizer.json").exists():
        pytest.skip("没有 minimind tokenizer，跳过与上游的对拍")

    pytest.importorskip("torch")
    pytest.importorskip("datasets")
    pytest.importorskip("transformers")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from dataset.lm_dataset import SFTDataset
    from transformers import AutoTokenizer

    from core.data import to_disk_row
    from core.tokens import TokenizerAdapter

    tk = AutoTokenizer.from_pretrained(str(repo / "model"))
    adapter = TokenizerAdapter(tk, str(repo / "model"))
    upstream = SFTDataset.__new__(SFTDataset)
    upstream.tokenizer = tk
    upstream.max_length = 512
    upstream.bos_id = tk(f"{tk.bos_token}assistant\n", add_special_tokens=False).input_ids
    upstream.eos_id = tk(f"{tk.eos_token}\n", add_special_tokens=False).input_ids

    tools = [
        {"type": "function", "function": {"name": "file_read", "description": "读取文件"}},
        {"type": "function", "function": {"name": "file_list", "description": "列出目录"}},
    ]
    for index in range(20):
        name = "file_read" if index % 2 else "file_list"
        row = to_disk_row(
            [
                {"role": "system", "content": "你是路由器。", "tools": tools},
                {"role": "user", "content": f"第 {index} 条：帮我处理一下 a{index}.ts"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": name, "arguments": {"path": f"a{index}.ts"}}}
                    ],
                },
            ]
        )
        prompt = upstream.create_chat_prompt(row["conversations"])
        assert adapter.render(row["conversations"], tools=tools) == prompt

        ids = tk(prompt).input_ids[: upstream.max_length]
        expected = upstream.generate_labels(ids)
        start, end = adapter.label_span(ids, upstream.max_length)
        actual = [-100] * len(ids)
        actual[start:end] = ids[start:end]
        assert actual == expected, f"第 {index} 条打标不一致"

