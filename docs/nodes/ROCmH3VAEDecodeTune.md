# ROCmH3VAEDecodeTune

Display name: `ROCm H3 VAE Decode (tile tune)` · Category: `ROCm Ninodes/Optimization` · Introduced: 2.3.32

Source: `rocm_nodes/core/h3_vae_tune.py` (V3 `io.ComfyNode`)

## What it does

Decodes a MiniMax-H3 latent with a temporarily changed native VAE spatial tiling plan, then restores the VAE's original `tile_size` and `tile_overlap_min`. Useful for comparing seam quality and speed on the same latent without modifying VAE weights or kernels. Defaults match the H3 native plan (`256` / `64`). Experimental: smaller overlaps can show seams.

The node validates that the VAE exposes the H3 split-tile attributes, requires multiples of 16, and rejects overlaps at least half the tile size. It reports dimensions, tile grid, temporal chunks, actual overlap, redundancy factor, and per-run decode time.

## Inputs

| Name | Type | Default | Range / options | Notes |
|---|---|---|---|---|
| `samples` | LATENT | — | required | H3 latent to decode. |
| `vae` | VAE | — | required | MiniMax-H3 video VAE. |
| `tile_size` | INT | `256` | 128 … 1024, step 16 | Spatial tile size in pixels. |
| `tile_overlap_min` | INT | `64` | 16 … 512, step 16 | Minimum inter-tile overlap in pixels. |
| `unload_models_first` | BOOLEAN | `False` | optional | Unload models and clear cache before decoding. |
| `runs` | INT | `1` | 1 … 5, optional | Repeat decode and report best time. |

## Outputs

| Name | Type | Notes |
|---|---|---|
| `IMAGE` | IMAGE | Decoded frames. |
| `report` | STRING | Tile plan and timing summary. |
