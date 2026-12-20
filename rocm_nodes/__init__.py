"""
RocM Ninodes: ROCM Optimized Nodes for ComfyUI

Main package for ROCm-optimized nodes for AMD GPUs with ROCm support.
Organized into core nodes and utility modules.
"""

__version__ = "2.3.16"
__author__ = "iGavroche"
__email__ = "nino2k@proton.me"
__description__ = "RocM-optimized ComfyUI nodes for AMD GPU performance"

# Runtime compatibility shims. These must run before ComfyUI instantiates a
# model, so keep them above the node imports.
try:
    from .utils.comfy_compat import patch_int8_embedding_fallback
    if patch_int8_embedding_fallback():
        print("[ROCm Ninodes] Patched ComfyUI int8 embedding fallback "
              "(dequantized tables no longer crash the text encoder)")
except Exception as e:
    print(f"[ROCm Ninodes] Compatibility shim unavailable: {e}")

# Import node mappings for ComfyUI compatibility
try:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except ImportError:
    # Fallback for testing environments
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', '__version__']

