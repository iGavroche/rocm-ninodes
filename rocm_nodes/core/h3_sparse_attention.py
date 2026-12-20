"""MiniMax-H3 sparse attention preset built on ComfyUI's block-sparse core.

The core Model Sparse Attention node exposes every model family and method
through a dynamic combo. H3 only needs Sol-Attn with the conditioning sinks,
so this node wraps the same core implementation with flat, H3-specific inputs.
"""

from comfy_api.latest import io
from comfy_extras.nodes_sparse_attention import apply_block_sparse_attention, parse_block_list


class ROCmH3SparseAttention(io.ComfyNode):
    """Sol-Attn block-sparse attention with MiniMax-H3 conditioning sinks."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ROCmH3SparseAttention",
            display_name="ROCm H3 Sparse Attention",
            category="ROCm Ninodes/Optimization",
            description="MiniMax-H3 Sol-Attn preset: block-sparse attention that keeps the packed "
                        "text/audio/reference rows exact and the target-audio query rows dense. "
                        "Put it on the MODEL wire after the model and LoRA loaders, last before "
                        "the guider. Faster and cleaner than Veda at 124-frame/480p sizes; Veda "
                        "wins on 244+ frame or 768p reference-heavy renders.",
            inputs=[
                io.Model.Input("model", tooltip="MiniMax-H3 model, after any LoRA loaders."),
                io.Float.Input("tau", default=1.3, min=0.0, max=4.0, step=0.05,
                               tooltip="Threshold in score-distribution sigmas. Higher is sparser: "
                                       "1.0 keeps ~16% of key blocks exact, 1.5 ~7%, 2.0 ~2.7%."),
                io.String.Input("dense_blocks", default="0,1", advanced=True,
                                tooltip="Transformer blocks that always run dense, e.g. '0,1,47-49'."),
                io.Int.Input("min_tokens", default=12288, min=0, max=1 << 20, step=512, advanced=True,
                             tooltip="Sequences shorter than this stay dense."),
                io.Int.Input("extra_tokens", default=256, min=0, max=256, step=64, advanced=True,
                             tooltip="Extra top-scoring tokens each query block attends beyond its "
                                     "selected blocks. Closer to dense for more attention time."),
                io.Combo.Input("sink_conditioning",
                               options=["exact_kv_and_rows", "exact_kv", "text_and_audio", "off"],
                               default="exact_kv_and_rows", advanced=True,
                               tooltip="exact_kv: every query attends the packed text/audio/reference "
                                       "rows exactly. exact_kv_and_rows: additionally runs the target-audio "
                                       "query rows dense (keeps generated audio intact). text_and_audio: "
                                       "keeps only text and audio exact and sparsifies reference images/"
                                       "videos too (faster with large video references). off: everything sparse."),
                io.Boolean.Input("verbose", default=False, advanced=True,
                                 tooltip="Log whether each attention shape used sparse attention or why it stayed dense."),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, tau=1.3, dense_blocks="0,1", min_tokens=12288, extra_tokens=256,
                sink_conditioning="exact_kv_and_rows", verbose=False) -> io.NodeOutput:
        patched = apply_block_sparse_attention(
            model,
            tau=tau,
            topk_ratio=0.0,
            vsa=False,
            spark_attn=False,
            start_percent=0.0,
            end_percent=1.0,
            min_tokens=min_tokens,
            dense_blocks=parse_block_list(dense_blocks),
            sink_conditioning=sink_conditioning,
            extra_tokens=extra_tokens,
            verbose=verbose,
        )
        return io.NodeOutput(patched)
