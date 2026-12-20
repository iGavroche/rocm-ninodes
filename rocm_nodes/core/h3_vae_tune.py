"""MiniMax-H3 VAE decode with tunable native tiling.

The H3 video VAE already tiles internally; this exposes its tile_size /
tile_overlap_min for one decode and reports the plan and timing, so seam
quality and speed can be compared on the same latent. The VAE weights and
kernels are untouched.
"""

import logging
import time

import torch
import comfy.model_management as mm
from comfy_api.latest import io

logger = logging.getLogger(__name__)

VAE_RATIO = 16


def _is_h3_vae(fsm):
    return all(hasattr(fsm, a) for a in ("split_tiles", "tile_size", "tile_overlap_min", "vae_ratio"))


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _plan(fsm, latent_shape):
    t, h_lat, w_lat = latent_shape[-3], latent_shape[-2], latent_shape[-1]
    h, w = h_lat * fsm.vae_ratio, w_lat * fsm.vae_ratio
    _, y_len, y_ov = fsm.split_tiles(h)
    _, x_len, x_ov = fsm.split_tiles(w)
    ovs = y_ov + x_ov
    chunks = 1
    if t > 1 and hasattr(fsm, "_decode_temporal_chunks"):
        _, chunks = fsm._decode_temporal_chunks(t)
    computed = sum(a * b for a in y_len for b in x_len)
    return {
        "w": w,
        "h": h,
        "rows": len(y_len),
        "cols": len(x_len),
        "tiles": len(y_len) * len(x_len),
        "min_overlap": min(ovs) if ovs else None,
        "redundancy": computed / float(h * w),
        "chunks": chunks,
    }


class ROCmH3VAEDecodeTune(io.ComfyNode):
    """Decode an H3 latent with adjustable native VAE tile size and overlap."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ROCmH3VAEDecodeTune",
            display_name="ROCm H3 VAE Decode (tile tune)",
            category="ROCm Ninodes/Optimization",
            description="MiniMax-H3 video VAE decode with adjustable spatial tiling and timing. "
                        "Changes the native VAE's tile_size / tile_overlap_min for one decode, then "
                        "restores them. Experimental: smaller overlaps can show seams.",
            inputs=[
                io.Latent.Input("samples", tooltip="H3 latent to decode."),
                io.Vae.Input("vae", tooltip="MiniMax-H3 video VAE (INT8 ConvRot or fp16)."),
                io.Int.Input("tile_size", default=256, min=128, max=1024, step=16,
                             tooltip="Spatial tile size in pixels (H3 default: 256). Multiple of 16."),
                io.Int.Input("tile_overlap_min", default=64, min=16, max=512, step=16,
                             tooltip="Minimum overlap between tiles in pixels (H3 default: 64). "
                                     "The decoder may use more to fill the frame."),
                io.Boolean.Input("unload_models_first", default=False, optional=True,
                                 tooltip="Unload the DiT and text encoder before decoding to free memory."),
                io.Int.Input("runs", default=1, min=1, max=5, optional=True,
                             tooltip="Benchmark: decode N times and report the best time."),
            ],
            outputs=[
                io.Image.Output(),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(cls, samples, vae, tile_size=256, tile_overlap_min=64,
                unload_models_first=False, runs=1) -> io.NodeOutput:
        latent = samples["samples"]
        if getattr(latent, "is_nested", False):
            latent = latent.unbind()[0]

        fsm = getattr(vae, "first_stage_model", None)
        if fsm is None or not _is_h3_vae(fsm):
            raise RuntimeError("This node only supports the MiniMax-H3 video VAE.")
        if tile_size % VAE_RATIO or tile_overlap_min % VAE_RATIO:
            raise ValueError("tile_size and tile_overlap_min must be multiples of 16.")
        if tile_overlap_min * 2 >= tile_size:
            raise ValueError("tile_overlap_min must be smaller than half of tile_size.")

        old = (fsm.tile_size, fsm.tile_overlap_min)
        times = []
        images = None
        try:
            fsm.tile_size, fsm.tile_overlap_min = tile_size, tile_overlap_min
            plan = _plan(fsm, latent.shape)

            if unload_models_first:
                mm.unload_all_models()
                mm.soft_empty_cache()

            for _ in range(runs):
                images = None
                _sync()
                t0 = time.perf_counter()
                images = vae.decode(latent)
                _sync()
                times.append(time.perf_counter() - t0)
        finally:
            fsm.tile_size, fsm.tile_overlap_min = old

        if len(images.shape) == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])

        frames = max(1, images.shape[0])
        best = min(times)
        ov = plan["min_overlap"]
        report = (
            f"H3 VAE | tile {tile_size} / overlap min {tile_overlap_min} | "
            f"{plan['w']}x{plan['h']}, {frames} frames | "
            f"{plan['tiles']} tiles ({plan['rows']}x{plan['cols']}) x {plan['chunks']} temporal chunks | "
            f"actual overlap {ov if ov is not None else '-'} px | "
            f"redundancy {plan['redundancy']:.2f}x | "
            f"decode {best:.1f} s ({best / frames * 1000:.0f} ms/frame)"
            + (f" | runs: {', '.join(f'{t:.1f}' for t in times)} s" if runs > 1 else "")
        )
        logger.info(report)
        print(report)
        return io.NodeOutput(images, report)
