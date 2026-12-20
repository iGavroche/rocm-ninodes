# ROCmH3SparseAttention

Display name: `ROCm H3 Sparse Attention` · Category: `ROCm Ninodes/Optimization` · Introduced: 2.3.32

Source: `rocm_nodes/core/h3_sparse_attention.py` (V3 `io.ComfyNode`)

## What it does

Flat MiniMax-H3 preset over ComfyUI's core Sol-Attn block-sparse attention (`comfy_extras.nodes_sparse_attention.apply_block_sparse_attention`). It keeps the packed text/audio/reference rows exact and leaves the target-audio query rows dense. Put it on the MODEL wire after model/LoRA loaders and last before the guider.

## Inputs

| Name | Type | Default | Range / options | Notes |
|---|---|---|---|---|
| `model` | MODEL | — | required | MiniMax-H3 model. |
| `tau` | FLOAT | `1.3` | 0.0 … 4.0, step 0.05 | Score threshold; higher is sparser. |
| `dense_blocks` | STRING | `"0,1"` | advanced | Blocks that always run dense, e.g. `0,1,47-49`. |
| `min_tokens` | INT | `12288` | 0 … 1<<20, step 512, advanced | Sequences shorter than this stay dense. |
| `extra_tokens` | INT | `256` | 0 … 256, step 64, advanced | Extra top-scoring tokens attended per query block. |
| `sink_conditioning` | combo | `exact_kv_and_rows` | `exact_kv_and_rows`, `exact_kv`, `text_and_audio`, `off`, advanced | Which text/audio/reference rows stay exact. |
| `verbose` | BOOLEAN | `False` | advanced | Log whether each attention shape used sparse attention. |

## Outputs

| Name | Type | Notes |
|---|---|---|
| `model` | MODEL | Patched model with block-sparse attention applied. |
