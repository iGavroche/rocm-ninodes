"""ComfyUI int8-embedding compatibility shim.

MiniMax-H3's Qwen3-VL text encoder stores its visual position embedding as
int8_tensorwise. Under DynamicVRAM a cast can hand back the table already
dequantized to bf16 while the module still reports int8, and the int8 gather
op rejects it. The shim must route plain rows through F.embedding and leave
the real int8 path untouched.
"""

import pytest
import torch

from rocm_nodes.utils.comfy_compat import (
    gather_embedding_rows,
    patch_int8_embedding_fallback,
)


def test_dequantized_rows_use_plain_embedding():
    table = torch.randn(8, 4, dtype=torch.bfloat16)
    indices = torch.tensor([0, 5, 2])

    def int8_gather(_qdata, _indices):
        raise AssertionError("int8 gather ran on an already-dequantized table")

    out = gather_embedding_rows(table, indices, int8_gather)
    assert torch.equal(out, table[indices])


def test_int8_rows_still_take_the_layout_path():
    table = torch.randint(-128, 127, (8, 4), dtype=torch.int8)
    indices = torch.tensor([0, 5, 2])
    calls = []

    def int8_gather(qdata, idx):
        calls.append((qdata, idx))
        return qdata[idx].to(torch.bfloat16) * 0.5

    out = gather_embedding_rows(table, indices, int8_gather)
    assert len(calls) == 1
    assert torch.equal(out, table[indices].to(torch.bfloat16) * 0.5)


def test_real_layout_accepts_a_plain_table_after_the_shim():
    int8 = pytest.importorskip("comfy_kitchen.tensor.int8")
    patch_int8_embedding_fallback()
    table = torch.randn(8, 4, dtype=torch.bfloat16)
    indices = torch.tensor([1, 6])

    out = int8.TensorWiseINT8Layout.dequantize_embedding(table, None, indices)
    assert torch.equal(out, table[indices])


def test_real_layout_keeps_the_int8_gather_after_the_shim():
    int8 = pytest.importorskip("comfy_kitchen.tensor.int8")
    patch_int8_embedding_fallback()
    layout = int8.TensorWiseINT8Layout
    params = layout.Params(
        scale=torch.tensor(0.5),
        orig_dtype=torch.bfloat16,
        orig_shape=(8, 4),
    )
    table = torch.randint(-128, 127, (8, 4), dtype=torch.int8)
    indices = torch.tensor([0, 5, 2])

    out = layout.dequantize_embedding(table, params, indices)
    expected = table[indices].to(torch.bfloat16) * 0.5
    assert torch.equal(out, expected)
