# ROCmH3RefCanvas

Display name: `ROCm H3 Reference Canvas` · Category: `ROCm Ninodes/Optimization` · Introduced: 2.3.32

Source: `rocm_nodes/core/h3_ref_canvas.py` (V3 `io.ComfyNode`)

## What it does

Scales MiniMax-H3 reference video frames to a smaller canvas before encoding. Reference tokens are conditioned on every sampling step, so lowering their resolution cuts cost throughout sampling.

- `match`: scales each reference frame down (never up) to the target generation's pixel area while preserving aspect ratio.
- `official`: fits the frame to the reference pipeline's fixed 768p canvas (`768 x 1344` max), falling back to downscaling the original if that would make it larger.

Dimensions are rounded to multiples of 32. Output is an IMAGE tensor.

## Inputs

| Name | Type | Default | Range / options | Notes |
|---|---|---|---|---|
| `image` | IMAGE | — | required | Reference frames, BHWC. |
| `width` | INT | `480` | 32 … 16384, step 32 | Target generation width. |
| `height` | INT | `864` | 32 … 16384, step 32 | Target generation height. |
| `canvas` | combo | `match` | `match`, `official` | Scaling strategy described above. |

## Outputs

| Name | Type | Notes |
|---|---|---|
| `IMAGE` | IMAGE | Resized reference frames (RGB). |

## Typical wiring

Place between the reference image/video source and the H3 reference-conditioning input, using the same width/height as the generation resolution selector.
