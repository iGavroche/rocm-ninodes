"""Automatic Sol/Veda dispatch for MiniMax-H3.

Below a token budget the core Sol producer is faster and as clean as Veda;
above it Veda's learned predictor wins. Both keep the packed text/audio/
reference rows exact, so the switch only changes which sparse kernel runs.
"""

import comfy.patcher_extension

from comfy.ldm.minimax.model import MiniMaxH3Model
from comfy_extras.nodes_sparse_attention import SparseAttnPatch, h3_eligible, h3_sparse_attention

_KEY = "rocm_h3_sol_below"


def _block_patch(block, index, patch, below):
    def attention(h, rope_freqs=None, transformer_options={}):
        return h3_sparse_attention(block.attn, h, rope_freqs, transformer_options, patch, index)

    def block_patch(args, extra):
        options = args["transformer_options"]
        layout = options.get("minimax_h3_layout")
        tokens = layout.seq_len if layout is not None else args["img"].shape[1] + args["txt"].shape[1]
        if tokens < below and h3_eligible(block.attn, args["img"], args["rope_freqs"], options, patch, index):
            args = {**args, "attention": attention}
        return extra["original_block"](args)

    return block_patch


def install(model, below, verbose=False):
    """Route H3 blocks below `below` packed tokens to core Sol, the rest to Veda."""
    model_sampling = model.get_model_object("model_sampling")
    patch = SparseAttnPatch(
        tau=1.3,
        topk_ratio=0.0,
        vsa=False,
        spark_attn=False,
        sigma_start=float(model_sampling.percent_to_sigma(0.0)),
        sigma_end=float(model_sampling.percent_to_sigma(1.0)),
        min_tokens=0,
        dense_blocks=[0, 1],
        sink_conditioning="exact_kv_and_rows",
        extra_tokens=256,
        verbose=verbose,
    )
    diffusion = model.get_model_object("diffusion_model")
    if not isinstance(diffusion, MiniMaxH3Model):
        return None
    for i, block in enumerate(diffusion.blocks):
        model.set_model_patch_replace(_block_patch(block, i, patch, below), "dit", "double_block", i)
    model.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_CLEANUP, _KEY, lambda model_patcher: patch.reset())
    return patch
