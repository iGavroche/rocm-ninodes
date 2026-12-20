"""
Utility functions for ROCM Ninodes.

This module contains helper functions organized by purpose:
- Memory management utilities
- Quantization detection and handling
- Benchmark utilities
- Debug utilities
"""

from .memory import (
    simple_memory_cleanup,
    gentle_memory_cleanup,
    aggressive_memory_cleanup,
    emergency_memory_cleanup,
    get_gpu_memory_info,
    check_memory_safety,
)
from .quantization import (
    detect_model_quantization,
    check_quantized_memory_safety,
    quantized_memory_cleanup,
)
from .debug import (
    DEBUG_MODE,
    save_debug_data,
    capture_timing,
    capture_memory_usage,
    log_debug,
)
from .comfy_compat import (
    gather_embedding_rows,
    patch_int8_embedding_fallback,
)

__all__ = [
    # Memory utilities
    'simple_memory_cleanup',
    'gentle_memory_cleanup',
    'aggressive_memory_cleanup',
    'emergency_memory_cleanup',
    'get_gpu_memory_info',
    'check_memory_safety',
    # Quantization
    'detect_model_quantization',
    'check_quantized_memory_safety',
    'quantized_memory_cleanup',
    # Debug
    'DEBUG_MODE',
    'save_debug_data',
    'capture_timing',
    'capture_memory_usage',
    'log_debug',
    # ComfyUI compatibility
    'gather_embedding_rows',
    'patch_int8_embedding_fallback',
]

