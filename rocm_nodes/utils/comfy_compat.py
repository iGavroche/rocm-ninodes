"""Runtime compatibility shims for ComfyUI's quantized ops.

ROCm Ninodes loads before any model is instantiated, so it can repair an
upstream ComfyUI / comfy_kitchen defect for the lifetime of the process
without editing files under the ComfyUI install (a ComfyUI update would
silently drop those edits).

Currently:

* **int8 embedding lookup with a dequantized table.** Under DynamicVRAM
  (and ComfyUI's CPU cast path) a cast can hand the int8 layout an
  already-dequantized bf16/fp16 embedding table while the module still
  reports ``quant_format = "int8_tensorwise"``. The int8 gather op then
  rejects it::

      No backend can handle 'dequantize_int8_embedding':
      eager: q: dtype torch.bfloat16 not in {torch.int8}

  MiniMax-H3's Qwen3-VL text encoder hits this in the visual position
  embedding the first time reference-image conditioning runs. When the
  rows are not int8 the table has already had its scale (and ConvRot)
  applied, so a plain ``torch.nn.functional.embedding`` gather is correct.
  Upstream: https://github.com/Comfy-Org/ComfyUI/issues/15545
"""

from __future__ import annotations

import logging

import torch

_LOG = logging.getLogger(__name__)
_PATCH_ATTR = "_rocm_ninodes_int8_embedding_fallback"
_APPLIED = False


def gather_embedding_rows(qdata, indices, dequantize):
    """Gather ``indices`` from ``qdata``, dequantizing only real int8 rows.

    ``dequantize(qdata, indices)`` is the layout's int8 gather. If a cast
    already materialized the table as bf16/fp16, calling the int8 kernel
    fails and the scale is already baked in, so use plain embedding.
    """
    if qdata.dtype == torch.int8:
        return dequantize(qdata, indices)
    return torch.nn.functional.embedding(indices, qdata)


def patch_int8_embedding_fallback() -> bool:
    """Guard comfy_kitchen's int8 embedding gather against plain tables.

    Returns ``True`` when the shim was installed by this call. Returns
    ``False`` when it was already installed or comfy_kitchen does not
    expose the expected layout (an older/newer ComfyUI); in that case the
    caller simply runs unpatched.
    """
    global _APPLIED
    if _APPLIED:
        return False
    try:
        from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout
    except Exception:
        return False
    try:
        original = TensorWiseINT8Layout.dequantize_embedding
    except AttributeError:
        return False
    if getattr(original, _PATCH_ATTR, False):
        _APPLIED = True
        return False

    def dequantize_embedding(cls, qdata, params, indices):
        if qdata.dtype != torch.int8:
            return torch.nn.functional.embedding(indices, qdata)
        return original(qdata, params, indices)

    setattr(dequantize_embedding, _PATCH_ATTR, True)
    TensorWiseINT8Layout.dequantize_embedding = classmethod(dequantize_embedding)
    _APPLIED = True
    _LOG.info(
        "ComfyUI int8 embedding fallback enabled: dequantized tables use "
        "F.embedding instead of dequantize_int8_embedding"
    )
    return True


__all__ = ["gather_embedding_rows", "patch_int8_embedding_fallback"]
