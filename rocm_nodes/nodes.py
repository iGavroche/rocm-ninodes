"""
Node registry for ROCM Ninodes.

This module imports all node classes and creates the NODE_CLASS_MAPPINGS
and NODE_DISPLAY_NAME_MAPPINGS required by ComfyUI.
"""

# Import all node classes from core modules
from .core.vae import (
    ROCmVAEDecode,
    ROCmVAEDecodeTiled,
    ROCmVAEPerformanceMonitor,
)

from .core.sampler import (
    ROCmKSampler,
    ROCmKSamplerAdvanced,
    ROCmSamplerPerformanceMonitor,
    ROCmSamplerCustomAdvanced,
)

from .core.checkpoint import (
    ROCmCheckpointLoader,
)

from .core.unet_loader import (
    ROCmDiffusionLoader,
)

from .core.gguf_loader import (
    ROCmGGUFLoader,
)

from .core.lora import (
    ROCmLoRALoader,
)

from .core.monitors import (
    ROCmFluxBenchmark,
    ROCmMemoryOptimizer,
)
from .core.h3_ref_canvas import ROCmH3RefCanvas
from .core.h3_vae_tune import ROCmH3VAEDecodeTune
from .core.h3_sparse_attention import ROCmH3SparseAttention
from .core.textgen_ltx2 import ROCmTextGenerateLTX2Prompt
from .core.llm_chat import ROCmLLMChat
try:
    from .core.h3_easycache import ROCmH3EasyCache
    _HAS_H3_EASYCACHE = True
except ImportError as e:
    # Old ComfyUI without comfy_extras.nodes_easycache — skip only this
    # node instead of killing the whole extension import.
    print(f"[ROCm Ninodes] ROCmH3EasyCache unavailable (needs recent ComfyUI): {e}")
    ROCmH3EasyCache = None
    _HAS_H3_EASYCACHE = False
try:
    from .core.seedvc import ROCmSeedVoiceConversion
    _HAS_SEEDVC = True
except ImportError as e:
    # Vendored Seed-VC deps missing — skip only this node.
    print(f"[ROCm Ninodes] ROCmSeedVoiceConversion unavailable: {e}")
    ROCmSeedVoiceConversion = None
    _HAS_SEEDVC = False

# Legacy v1 names (ROCMOptimized*) are kept so workflows saved with the old
# naming still load. Each alias gets its own subclass flagged DEPRECATED: the
# node search then only offers the canonical ROCm* names, while old workflows
# keep resolving the alias to the same implementation.
def _legacy_alias(cls):
    return type(cls.__name__ + "Legacy", (cls,), {"DEPRECATED": True})

_LEGACY_ALIASES = {
    "ROCMOptimizedCheckpointLoader": ROCmCheckpointLoader,
    "ROCMOptimizedVAEDecode": ROCmVAEDecode,
    "ROCMOptimizedVAEDecodeV2Phase3": ROCmVAEDecode,
    "ROCMOptimizedVAEDecodeTiled": ROCmVAEDecodeTiled,
    "ROCMVAEPerformanceMonitor": ROCmVAEPerformanceMonitor,
    "ROCMOptimizedKSampler": ROCmKSampler,
    "ROCMOptimizedKSamplerAdvanced": ROCmKSamplerAdvanced,
    "ROCMSamplerPerformanceMonitor": ROCmSamplerPerformanceMonitor,
    "ROCMSamplerCustomAdvanced": ROCmSamplerCustomAdvanced,
    "ROCMFluxBenchmark": ROCmFluxBenchmark,
    "ROCMMemoryOptimizer": ROCmMemoryOptimizer,
    "ROCMLoRALoader": ROCmLoRALoader,
}

# Define node class mappings for ComfyUI.
NODE_CLASS_MAPPINGS = {
    # --- Canonical names (ROCm prefix) ---
    "ROCmCheckpointLoader": ROCmCheckpointLoader,
    "ROCmDiffusionLoader": ROCmDiffusionLoader,
    "ROCmGGUFLoader": ROCmGGUFLoader,
    "ROCmVAEDecode": ROCmVAEDecode,
    "ROCmVAEDecodeTiled": ROCmVAEDecodeTiled,
    "ROCmVAEPerformanceMonitor": ROCmVAEPerformanceMonitor,
    "ROCmKSampler": ROCmKSampler,
    "ROCmKSamplerAdvanced": ROCmKSamplerAdvanced,
    "ROCmSamplerCustomAdvanced": ROCmSamplerCustomAdvanced,
    "ROCmSamplerPerformanceMonitor": ROCmSamplerPerformanceMonitor,
    "ROCmFluxBenchmark": ROCmFluxBenchmark,
    "ROCmMemoryOptimizer": ROCmMemoryOptimizer,
    "ROCmLoRALoader": ROCmLoRALoader,
    "ROCmTextGenerateLTX2Prompt": ROCmTextGenerateLTX2Prompt,
    "ROCmLLMChat": ROCmLLMChat,
    "ROCmH3RefCanvas": ROCmH3RefCanvas,
    "ROCmH3VAEDecodeTune": ROCmH3VAEDecodeTune,
    "ROCmH3SparseAttention": ROCmH3SparseAttention,
    **({"ROCmH3EasyCache": ROCmH3EasyCache} if _HAS_H3_EASYCACHE else {}),
    **({"ROCmSeedVoiceConversion": ROCmSeedVoiceConversion} if _HAS_SEEDVC else {}),

    # --- Legacy aliases (deprecated, hidden from node search) ---
    **{name: _legacy_alias(cls) for name, cls in _LEGACY_ALIASES.items()},
}

# Define display name mappings for ComfyUI
NODE_DISPLAY_NAME_MAPPINGS = {
    "ROCmCheckpointLoader": "ROCm Checkpoint Loader",
    "ROCmDiffusionLoader": "ROCm Diffusion Loader",
    "ROCmGGUFLoader": "ROCm GGUF Loader",
    "ROCmVAEDecode": "ROCm VAE Decode",
    "ROCmVAEDecodeTiled": "ROCm VAE Decode Tiled",
    "ROCmVAEPerformanceMonitor": "ROCm VAE Performance Monitor",
    "ROCMOptimizedVAEDecodeV2Phase3": "ROCm VAE Decode",
    "ROCmKSampler": "ROCm KSampler",
    "ROCmSamplerCustomAdvanced": "ROCm SamplerCustomAdvanced",
    "ROCmSamplerPerformanceMonitor": "ROCm Sampler Performance Monitor",
    "ROCmKSamplerAdvanced": "ROCm KSampler Advanced",
    "ROCmFluxBenchmark": "ROCm Flux Benchmark",
    "ROCmMemoryOptimizer": "ROCm Memory Optimizer",
    "ROCmLoRALoader": "ROCm LoRA Loader",
    "ROCmTextGenerateLTX2Prompt": "ROCm Text Generate LTX2 Prompt",
    "ROCmLLMChat": "ROCm LLM Chat",
    "ROCmH3RefCanvas": "ROCm H3 Reference Canvas",
    "ROCmH3VAEDecodeTune": "ROCm H3 VAE Decode (tile tune)",
    "ROCmH3SparseAttention": "ROCm H3 Sparse Attention",
    **({"ROCmH3EasyCache": "ROCm H3 EasyCache"} if _HAS_H3_EASYCACHE else {}),
    **({"ROCmSeedVoiceConversion": "ROCm Seed Voice Conversion"} if _HAS_SEEDVC else {}),
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
