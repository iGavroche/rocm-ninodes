"""
Sampler nodes for ROCM Ninodes.

Contains all sampler-related node implementations:
- ROCmKSampler: Basic ROCm-optimized sampler
- ROCmKSamplerAdvanced: Advanced sampler with more control
- ROCmSamplerPerformanceMonitor: Performance monitoring and recommendations
"""

import time
import logging
from typing import Dict, Any, Tuple, Optional

import torch
import comfy.model_management as model_management
import comfy.utils
import comfy.model_patcher
import comfy.ldm.modules.attention
import comfy.sample
import comfy.samplers
import latent_preview
from comfy_api.latest import io

from ..utils.memory import (
    gentle_memory_cleanup,
    emergency_memory_cleanup,
    get_gpu_memory_info,
)
from ..utils.debug import (
    DEBUG_MODE,
    log_debug,
    capture_timing,
    capture_memory_usage,
)
from ..utils.architecture import (
    detect_architecture,
    detect_model_sampling_type,
    apply_rocm_backend_settings,
)


ATTENTION_BACKENDS = ["auto", "pytorch", "comfy_kitchen_int8", "flash"]


def apply_attention_backend(target, attention_backend):
    """Select the dense attention implementation for one sampling call.

    Works on a ModelPatcher or a guider. Writes through a clone of the
    target's model options so the shared options stay untouched. Nodes that
    install their own override and re-install it every step (block-sparse
    attention) end up on top of this one and chain down to it as their dense
    backend.
    """
    attention_function = comfy.ldm.modules.attention.get_attention_function(attention_backend, None)
    if attention_function is None:
        logging.warning("Attention backend '%s' is unavailable; using PyTorch attention.", attention_backend)
        attention_function = comfy.ldm.modules.attention.get_attention_function("pytorch")

    target.model_options = comfy.model_patcher.create_model_options_clone(target.model_options)
    transformer_options = target.model_options.setdefault("transformer_options", {})

    def attention_override(func, *args, **kwargs):
        return attention_function(*args, **kwargs)

    if hasattr(attention_function, "container_function") and attention_function.container_function is not None:
        attention_override.container_function = attention_function.container_function

    transformer_options["optimized_attention_override"] = attention_override
    print(f"🧠 Attention backend: {attention_backend}", flush=True)


class ROCmKSampler:
    """
    Stock KSampler behavior under ROCm category for compatibility.
    Auto-detects GPU architecture and model type for optimal settings.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The model to sample from"}),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xffffffffffffffff,
                    "tooltip": "Random seed for generation"
                }),
                "steps": ("INT", {
                    "default": 20,
                    "min": 1,
                    "max": 10000,
                    "tooltip": "Number of sampling steps"
                }),
                "cfg": ("FLOAT", {
                    "default": 8.0,
                    "min": 0.0,
                    "max": 100.0,
                    "step": 0.1,
                    "round": 0.01,
                    "tooltip": "Classifier-free guidance scale"
                }),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {
                    "tooltip": "Sampling algorithm to use"
                }),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {
                    "tooltip": "Scheduler for noise timesteps"
                }),
                "positive": ("CONDITIONING", {"tooltip": "Positive conditioning"}),
                "negative": ("CONDITIONING", {"tooltip": "Negative conditioning"}),
                "latent_image": ("LATENT", {"tooltip": "Latent image to sample from"}),
                "denoise": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "Denoising strength"
                })
            },
            "optional": {
                "optimize_for_video": ("BOOLEAN", {"default": False, "tooltip": "Disable previews/progress for multi-frame latents"}),
                "compatibility_mode": ("BOOLEAN", {"default": False, "tooltip": "Force pure stock behavior"}),
                "attention_backend": (ATTENTION_BACKENDS, {
                    "default": "auto",
                    "tooltip": "Dense attention implementation for this sampling call. 'auto' keeps the ComfyUI default. comfy_kitchen_int8 is faster on long self-attention (4k+ tokens) on gfx1151 but slower on short cross-attention; unavailable backends fall back to PyTorch attention."
                })
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "ROCm Ninodes/Sampling"
    DESCRIPTION = "KSampler with auto-detected architecture and model optimizations"

    def sample(self, model, seed, steps, cfg, sampler_name, scheduler, positive, negative,
               latent_image, denoise=1.0, optimize_for_video=False, compatibility_mode=False,
               attention_backend="auto"):
        # ── Auto-detect architecture and model type ──────────────────────────
        arch_info = detect_architecture()
        model_info = detect_model_sampling_type(model)

        if attention_backend != "auto":
            model = model.clone()
            apply_attention_backend(model, attention_backend)

        if not compatibility_mode:
            apply_rocm_backend_settings(arch_info)

            # Aggressive cleanup for high-memory models (Ideogram4 etc.)
            if model_info["has_high_memory"]:
                print(f"💾 High-memory model detected (factor: {model_info['memory_usage_factor']}) — cleaning up")
                emergency_memory_cleanup()

            # Log model type
            if model_info["model_type"] == "flow":
                print(f"🌊 Flow-matching model detected ({model_info['latent_channels']}ch latent)")
            elif model_info["is_pixel_space"]:
                print(f"📷 Pixel-space model detected — no VAE decode needed downstream")
            elif model_info["has_high_memory"]:
                print(f"🔋 Large model detected — memory management enabled")

        latent = latent_image
        latent_image_tensor = latent["samples"]
        latent_image_tensor = comfy.sample.fix_empty_latent_channels(
            model, latent_image_tensor,
            latent.get("downscale_ratio_spacial", None),
            latent.get("downscale_ratio_temporal", None)
        )

        batch_inds = latent["batch_index"] if "batch_index" in latent else None
        noise = comfy.sample.prepare_noise(latent_image_tensor, seed, batch_inds)

        noise_mask = None
        if "noise_mask" in latent:
            noise_mask = latent["noise_mask"]

        # Optional ROCm-aware knobs (default to stock behavior)
        use_video_optim = False
        is_video_workflow = False
        if not compatibility_mode and optimize_for_video and latent_image_tensor.ndim == 5 and latent_image_tensor.shape[2] > 1:
            use_video_optim = True
            is_video_workflow = True

        disable_pbar = use_video_optim

        pbar = comfy.utils.ProgressBar(steps)

        last_update_time = [time.time()]
        start_time = time.time()

        def enhanced_callback(step, x0, x, total_steps):
            current_time = time.time()

            if current_time - last_update_time[0] >= 0.3 or step == total_steps - 1:
                preview_bytes = None
                if not is_video_workflow and step % 5 == 0:
                    try:
                        previewer = latent_preview.get_previewer(model.load_device, model.model.latent_format)
                        if previewer:
                            preview_bytes = previewer.decode_latent_to_preview_image("JPEG", x0)
                    except Exception as e:
                        print(f"⚠ ROCm sampler preview failed (will retry next step): {type(e).__name__}: {e}", flush=True)
                        preview_bytes = None

                try:
                    pbar.update_absolute(step + 1, total_steps, preview=preview_bytes)
                except:
                    pass
                last_update_time[0] = current_time

            progress_pct = ((step + 1) / total_steps) * 100
            elapsed = current_time - start_time
            if step > 0:
                est_total = elapsed / ((step + 1) / total_steps)
                est_remaining = est_total - elapsed
                avg_time_per_step = elapsed / (step + 1)
                workflow_type = "Video" if is_video_workflow else "Image"
                print(f"📊 {workflow_type} KSampler: Step {step + 1}/{total_steps} ({progress_pct:.1f}%) | "
                      f"Elapsed: {elapsed:.1f}s | Remaining: ~{est_remaining:.1f}s | "
                      f"Avg: {avg_time_per_step:.2f}s/step", flush=True)
            else:
                workflow_type = "Video" if is_video_workflow else "Image"
                print(f"📊 {workflow_type} KSampler: Step {step + 1}/{total_steps} ({progress_pct:.1f}%) | Starting...", flush=True)

        callback = enhanced_callback

        print(f"🚀 Starting sampling: {steps} steps, CFG {cfg}, {sampler_name} ({scheduler})", flush=True)
        samples = comfy.sample.sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image_tensor,
                                      denoise=denoise, noise_mask=noise_mask, callback=callback, disable_pbar=disable_pbar, seed=seed)
        print(f"✅ Sampling completed", flush=True)

        # Gentle cleanup after sampling (if model was large)
        if model_info["has_high_memory"]:
            gentle_memory_cleanup()

        out = latent.copy()
        out.pop("downscale_ratio_spacial", None)
        out.pop("downscale_ratio_temporal", None)
        out["samples"] = samples
        return (out,)


class ROCmKSamplerAdvanced:
    """
    Stock KSampler (Advanced) - exact copy from ComfyUI.

    This is a 1:1 copy to ensure identical behavior.
    No ROCm-specific modifications.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {"required":
                    {"model": ("MODEL",),
                    "add_noise": (["enable", "disable"], ),
                    "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                    "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                    "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step":0.1, "round": 0.01}),
                    "sampler_name": (comfy.samplers.KSampler.SAMPLERS, ),
                    "scheduler": (comfy.samplers.KSampler.SCHEDULERS, ),
                    "positive": ("CONDITIONING", ),
                    "negative": ("CONDITIONING", ),
                    "latent_image": ("LATENT", ),
                    "start_at_step": ("INT", {"default": 0, "min": 0, "max": 10000}),
                    "end_at_step": ("INT", {"default": 10000, "min": 0, "max": 10000}),
                    "return_with_leftover_noise": (["disable", "enable"], ),
                     },
                "optional": {
                    "optimize_for_video": ("BOOLEAN", {"default": False, "tooltip": "Disable previews/progress for multi-frame latents"}),
                    "compatibility_mode": ("BOOLEAN", {"default": False, "tooltip": "Force pure stock behavior"}),
                    "attention_backend": (ATTENTION_BACKENDS, {
                        "default": "auto",
                        "tooltip": "Dense attention implementation for this sampling call. 'auto' keeps the ComfyUI default. comfy_kitchen_int8 is faster on long self-attention (4k+ tokens) on gfx1151 but slower on short cross-attention; unavailable backends fall back to PyTorch attention."
                    })
                }
                }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "ROCm Ninodes/Sampling"
    DESCRIPTION = "Advanced KSampler with step control (stock ComfyUI implementation)"

    def sample(self, model, add_noise, noise_seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, start_at_step, end_at_step, return_with_leftover_noise, denoise=1.0, optimize_for_video=False, compatibility_mode=False, attention_backend="auto"):
        arch_info = detect_architecture()
        model_info = detect_model_sampling_type(model)

        if attention_backend != "auto":
            model = model.clone()
            apply_attention_backend(model, attention_backend)

        if not compatibility_mode:
            apply_rocm_backend_settings(arch_info)

            if model_info["has_high_memory"]:
                print(f"💾 High-memory model detected (factor: {model_info['memory_usage_factor']}) — cleaning up")
                emergency_memory_cleanup()

            if model_info["model_type"] == "flow":
                print(f"🌊 Flow-matching model detected ({model_info['latent_channels']}ch latent)")
            elif model_info["is_pixel_space"]:
                print(f"📷 Pixel-space model detected — no VAE decode needed downstream")

        force_full_denoise = True
        if return_with_leftover_noise == "enable":
            force_full_denoise = False
        disable_noise = False
        if add_noise == "disable":
            disable_noise = True

        latent = latent_image
        latent_image_tensor = latent["samples"]
        latent_image_tensor = comfy.sample.fix_empty_latent_channels(
            model, latent_image_tensor,
            latent.get("downscale_ratio_spacial", None),
            latent.get("downscale_ratio_temporal", None)
        )

        if disable_noise:
            noise = torch.zeros(latent_image_tensor.size(), dtype=latent_image_tensor.dtype, layout=latent_image_tensor.layout, device="cpu")
        else:
            batch_inds = latent["batch_index"] if "batch_index" in latent else None
            noise = comfy.sample.prepare_noise(latent_image_tensor, noise_seed, batch_inds)

        noise_mask = None
        if "noise_mask" in latent:
            noise_mask = latent["noise_mask"]

        use_video_optim = False
        is_video_workflow = False
        if not compatibility_mode and optimize_for_video and latent_image_tensor.ndim == 5 and latent_image_tensor.shape[2] > 1:
            use_video_optim = True
            is_video_workflow = True

        disable_pbar = use_video_optim

        pbar = comfy.utils.ProgressBar(steps)

        last_update_time = [time.time()]
        start_time = time.time()

        def enhanced_callback(step, x0, x, total_steps):
            current_time = time.time()

            if current_time - last_update_time[0] >= 0.3 or step == total_steps - 1:
                preview_bytes = None
                if not is_video_workflow and step % 5 == 0:
                    try:
                        previewer = latent_preview.get_previewer(model.load_device, model.model.latent_format)
                        if previewer:
                            preview_bytes = previewer.decode_latent_to_preview_image("JPEG", x0)
                    except Exception as e:
                        print(f"⚠ ROCm sampler preview failed (will retry next step): {type(e).__name__}: {e}", flush=True)
                        preview_bytes = None

                try:
                    pbar.update_absolute(step + 1, total_steps, preview=preview_bytes)
                except:
                    pass
                last_update_time[0] = current_time

            progress_pct = ((step + 1) / total_steps) * 100
            elapsed = current_time - start_time
            if step > 0:
                est_total = elapsed / ((step + 1) / total_steps)
                est_remaining = est_total - elapsed
                avg_time_per_step = elapsed / (step + 1)
                workflow_type = "Video" if is_video_workflow else "Image"
                print(f"📊 Advanced {workflow_type} KSampler: Step {step + 1}/{total_steps} ({progress_pct:.1f}%) | "
                      f"Elapsed: {elapsed:.1f}s | Remaining: ~{est_remaining:.1f}s | "
                      f"Avg: {avg_time_per_step:.2f}s/step", flush=True)
            else:
                workflow_type = "Video" if is_video_workflow else "Image"
                print(f"📊 Advanced {workflow_type} KSampler: Step {step + 1}/{total_steps} ({progress_pct:.1f}%) | Starting...", flush=True)

        callback = enhanced_callback

        print(f"🚀 Starting advanced sampling: {steps} steps (range: {start_at_step}-{end_at_step}), CFG {cfg}, {sampler_name} ({scheduler})", flush=True)
        samples = comfy.sample.sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image_tensor,
                                      denoise=denoise, disable_noise=disable_noise, start_step=start_at_step, last_step=end_at_step,
                                      force_full_denoise=force_full_denoise, noise_mask=noise_mask, callback=callback, disable_pbar=disable_pbar, seed=noise_seed)
        print(f"✅ Advanced sampling completed", flush=True)

        if model_info["has_high_memory"]:
            gentle_memory_cleanup()

        out = latent.copy()
        out.pop("downscale_ratio_spacial", None)
        out.pop("downscale_ratio_temporal", None)
        out["samples"] = samples
        return (out,)


class ROCmSamplerPerformanceMonitor:
    """Monitor sampler performance and provide optimization suggestions"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Model to analyze"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("DEVICE_INFO", "PERFORMANCE_TIPS", "OPTIMAL_SETTINGS")
    FUNCTION = "analyze"
    CATEGORY = "ROCm Ninodes/Sampling"
    DESCRIPTION = "Analyze sampler performance and provide optimization recommendations"

    def analyze(self, model):
        arch_info = detect_architecture()
        model_info = detect_model_sampling_type(model)

        device_info = f"Architecture: {arch_info['family']}\n"
        device_info += f"APU mode: {arch_info['is_apu']}\n"

        try:
            device = model_management.get_torch_device()
            model_dtype = model.model_dtype()
            device_info += f"Model device: {device}\n"
            device_info += f"Model dtype: {model_dtype}\n"
        except:
            device_info += "Model info unavailable\n"

        if torch.cuda.is_available():
            try:
                device_name = torch.cuda.get_device_name(0)
                device_info += f"GPU: {device_name}\n"
            except:
                device_info += "GPU: AMD (ROCm)\n"

        device_info += f"Sampling type: {model_info['model_type']}\n"
        device_info += f"Latent channels: {model_info['latent_channels']}\n"
        device_info += f"Memory factor: {model_info['memory_usage_factor']}x\n"

        tips = []
        settings = []

        is_amd = arch_info["family"] != "cpu"

        # Model-type tips
        if model_info["is_pixel_space"]:
            tips.append("• Pixel-space model — no VAE decode needed, lower overall memory")
            settings.append("No VAE decode configuration needed")
        elif model_info["model_type"] == "flow":
            tips.append("• Flow-matching model — use euler / dpmpp_sde / dpmpp_2m samplers")
            tips.append("• sgm_uniform scheduler recommended for flow matching")
            if model_info["latent_channels"] >= 128:
                tips.append(f"• Large latent format ({model_info['latent_channels']}ch) — ensure adequate memory")
        elif model_info["model_type"] == "eps":
            tips.append("• Standard noise-prediction model")
        elif model_info["model_type"] == "v_prediction":
            tips.append("• V-prediction model")
        else:
            tips.append("• Unknown model type — standard settings applied")

        # Architecture tips
        if is_amd:
            pref = arch_info.get("preferred_precision", "fp16")
            tips.append(f"• {pref.upper()} recommended for {arch_info['family']}")
            tips.append("• Enable ROCm optimizations for best results")
            if arch_info["is_apu"]:
                tips.append("• APU mode: disable smart-memory for unified memory")
            settings.append(f"Recommended precision: {pref}")
            settings.append("Recommended samplers: euler, dpmpp_2m, dpmpp_sde")
            settings.append(f"Recommended schedulers: sgm_uniform, normal")
        else:
            tips.append("• Use fp16 or bf16 for better performance")
            settings.append("Recommended precision: auto")
            settings.append("Recommended samplers: dpmpp_2m, dpmpp_sde")

        return (
            device_info,
            "\n".join(tips),
            "\n".join(settings)
        )


class ROCmSamplerCustomAdvanced(io.ComfyNode):
    """
    Drop-in replacement for SamplerCustomAdvanced with ROCm optimizations.

    Preserves the exact same interface (noise, guider, sampler, sigmas, latent_image)
    while adding architecture-aware ROCm backend tuning, memory management for
    high-memory models (LTX Video, etc.), and detailed per-step progress tracking.

    Key enhancements over stock SamplerCustomAdvanced:
    - Auto-detects AMD GPU architecture and applies optimal backend settings
    - Emergency memory defrag for high-memory models (128ch latents)
    - Enhanced callback with ETA and per-step timing
    - Per-model dense attention backend selection (Comfy Kitchen INT8, PyTorch, flash)
    - Gentle post-sample memory cleanup
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ROCmSamplerCustomAdvanced",
            display_name="ROCm SamplerCustomAdvanced",
            category="ROCm Ninodes/Sampling",
            description="Drop-in replacement for SamplerCustomAdvanced with ROCm memory management, backend tuning, and detailed progress tracking. Particularly beneficial for high-memory models like LTX Video (128ch latent).",
            inputs=[
                io.Noise.Input("noise"),
                io.Guider.Input("guider"),
                io.Sampler.Input("sampler"),
                io.Sigmas.Input("sigmas"),
                io.Latent.Input("latent_image"),
                io.Boolean.Input("compatibility_mode", optional=True, default=False, advanced=True,
                    tooltip="Skip all ROCm optimizations, force pure stock behavior"),
                io.Combo.Input("attention_backend", options=ATTENTION_BACKENDS, optional=True, default="auto", advanced=True,
                    tooltip="Dense attention implementation for this sampling call. 'auto' keeps the ComfyUI default. Comfy Kitchen INT8 is the fastest on long self-attention but slower on short cross-attention; unavailable backends fall back to PyTorch attention."),
            ],
            outputs=[
                io.Latent.Output(display_name="output"),
                io.Latent.Output(display_name="denoised_output"),
            ]
        )

    @classmethod
    def execute(cls, noise, guider, sampler, sigmas, latent_image,
                compatibility_mode=False, attention_backend="auto") -> io.NodeOutput:
        model = guider.model_patcher
        arch_info = detect_architecture()
        is_rocm = bool(getattr(torch.version, 'hip', None))
        model_info = detect_model_sampling_type(model)

        # ── Attention backend ─────────────────────────────────────────
        if attention_backend != "auto":
            apply_attention_backend(guider, attention_backend)

        # ── ROCm info logging + backend tuning ────────────────────────
        if not compatibility_mode:
            apply_rocm_backend_settings(arch_info)

            if is_rocm:
                arch_str = model_info.get("model_architecture", "").upper()
                print(f"🚀 ROCm detected on {arch_info['family']} "
                      f"({arch_info.get('arch_name', 'unknown')})"
                      f"{f' — {arch_str}' if arch_str and arch_str != 'UNKNOWN' else ''}",
                      flush=True)

            if model_info["model_type"] == "flow":
                print(f"🌊 Flow-matching model ({model_info['latent_channels']}ch)", flush=True)

            if model_info.get("has_high_memory"):
                print(f"💾 High-memory model detected (factor: "
                      f"{model_info['memory_usage_factor']}) — cleaning up before sampling",
                      flush=True)
                emergency_memory_cleanup()

        # ── Stock SamplerCustomAdvanced logic ──────────────────────────
        latent = latent_image
        latent_image_tensor = latent["samples"]
        latent = latent.copy()
        latent_image_tensor = comfy.sample.fix_empty_latent_channels(
            guider.model_patcher, latent_image_tensor,
            latent.get("downscale_ratio_spacial", None),
            latent.get("downscale_ratio_temporal", None)
        )
        latent["samples"] = latent_image_tensor

        noise_mask = None
        if "noise_mask" in latent:
            noise_mask = latent["noise_mask"]

        x0_output = {}
        total_steps = sigmas.shape[-1] - 1

        # ── Auto-detect video (5D latent with T > 1) ──────────────────────
        is_video = latent_image_tensor.ndim == 5 and latent_image_tensor.shape[2] > 1

        # ── Create previewer once (like stock prepare_callback) ──────────
        previewer = None
        if not is_video:
            try:
                previewer = latent_preview.get_previewer(
                    guider.model_patcher.load_device,
                    guider.model_patcher.model.latent_format
                )
            except Exception:
                pass

        pbar = comfy.utils.ProgressBar(total_steps)
        last_update_time = [time.time()]
        start_time = time.time()
        reported_milestones = set()

        def enhanced_callback(step, x0, x, total_steps):
            comfy.model_management.throw_exception_if_processing_interrupted()
            if x0 is not None:
                x0_output["x0"] = x0

            current_time = time.time()
            progress_pct = ((step + 1) / total_steps) * 100
            pct_key = (int(progress_pct) // 10) * 10

            if current_time - last_update_time[0] >= 0.3 or step == total_steps - 1:
                preview_bytes = None
                if previewer and step % 5 == 0:
                    try:
                        preview_bytes = previewer.decode_latent_to_preview_image("JPEG", x0)
                    except Exception as e:
                        print(f"⚠ ROCm sampler preview failed (will retry next step): {type(e).__name__}: {e}", flush=True)
                        preview_bytes = None
                try:
                    pbar.update_absolute(step + 1, total_steps, preview=preview_bytes)
                except Exception:
                    pass
                last_update_time[0] = current_time

            if step == 0 or step == total_steps - 1 or pct_key not in reported_milestones:
                reported_milestones.add(pct_key)
                elapsed = current_time - start_time
                if step == 0:
                    print(f"📊 ROCm CustomAdvanced: Starting {total_steps} steps...", flush=True)
                else:
                    avg = elapsed / (step + 1)
                    est_total = elapsed / ((step + 1) / total_steps)
                    est_remaining = est_total - elapsed
                    print(f"📊 ROCm CustomAdvanced: {progress_pct:.0f}% | "
                          f"Step {step + 1}/{total_steps} | "
                          f"{elapsed:.1f}s elapsed ~{est_remaining:.1f}s remain "
                          f"({avg:.2f}s/step)", flush=True)

        callback = enhanced_callback
        disable_pbar = is_video or not comfy.utils.PROGRESS_BAR_ENABLED

        # ── VRAM safety check ──────────────────────────────────────────
        if not compatibility_mode and torch.cuda.is_available():
            try:
                _, _, _, free = get_gpu_memory_info(
                    is_apu=arch_info.get("is_apu", False)
                )
                if free is not None:
                    free_gb = free / (1024**3)
                    total_avail = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    used_gb = total_avail - free_gb
                    if free_gb < 2.0 or used_gb > total_avail * 0.95:
                        arch_name = model_info.get("model_architecture", "unknown").upper()
                        print(
                            f"⚠️  Low VRAM: ~{free_gb:.1f}GB free "
                            f"({arch_name} model, factor "
                            f"{model_info.get('memory_usage_factor', '?')}x). "
                            f"OOM / illegal memory access likely. "
                            f"Try: disable CacheDiT, remove --reserve-vram, "
                            f"reduce frame count, or use --use-pytorch-cross-attention",
                            flush=True
                        )
            except Exception:
                pass

        # ── Sampling ────────────────────────────────────────────────────
        print(f"🚀 ROCm SamplerCustomAdvanced: {total_steps} steps"
              f"{' (video mode)' if is_video else ''}", flush=True)
        samples = guider.sample(
            noise.generate_noise(latent), latent_image_tensor, sampler, sigmas,
            denoise_mask=noise_mask, callback=callback, disable_pbar=disable_pbar,
            seed=noise.seed
        )

        samples = samples.to(comfy.model_management.intermediate_device())
        elapsed = time.time() - start_time
        print(f"✅ ROCm SamplerCustomAdvanced: {total_steps} steps in {elapsed:.1f}s "
              f"({total_steps / elapsed:.2f} it/s)", flush=True)

        # ── Build output (identical to stock) ──────────────────────────
        out = latent.copy()
        out.pop("downscale_ratio_spacial", None)
        out.pop("downscale_ratio_temporal", None)
        out["samples"] = samples
        if "x0" in x0_output:
            x0 = x0_output["x0"]
            if samples.is_nested and not x0.is_nested:
                latent_shapes = [x.shape for x in samples.unbind()]
                x0 = comfy.nested_tensor.NestedTensor(
                    comfy.utils.unpack_latents(x0, latent_shapes)
                )
            x0_out = guider.model_patcher.model.process_latent_out(x0.cpu())
            out_denoised = latent.copy()
            out_denoised["samples"] = x0_out
        else:
            out_denoised = out

        return io.NodeOutput(out, out_denoised)
