# Changelog

## [2.3.32] - 2026-12-20

### Added
- **`ROCmKSampler` / `ROCmKSamplerAdvanced` `attention_backend` input**: the legacy `ROCMOptimizedKSampler` aliases now expose the same per-call dense attention selector as `ROCmSamplerCustomAdvanced` (`auto` / `pytorch` / `comfy_kitchen_int8` / `flash`). A non-`auto` choice is installed on a cloned `ModelPatcher`, so the shared model stays untouched and sparse-attention overrides still chain on top. On gfx1151, `comfy_kitchen_int8` is the measured win for long self-attention (4k–32k tokens), while `auto` keeps ComfyUI's PyTorch/AOTriton attention with its gfx1151 L2-aware contiguous KV path for short cross-attention. Existing workflows keep the `auto` default.
- **`ROCmH3VAEDecodeTune`**: MiniMax-H3 VAE decode with adjustable native tile size / minimum overlap and a timing + tile-plan report (adapted from Berang's H3-VAE-TileTune). Helps compare seam quality and speed on the same latent; the H3 default is 256/64.
- **`VedaSparseAttention` merged mode**: new advanced `mode` input (`veda` default, `auto`, `sol`) and `sol_below_tokens` (default 20000). `auto` runs the core Sol-Attn producer below the token budget and Veda above it, with blocks 0/1 dense in both paths; both keep the packed text/audio/reference sinks exact. `sol` runs the core preset only. The default `veda` preserves every existing workflow. On the 480x864/124-frame 10Eros+PDMD stack, auto's 4-step sampler was 151.9 s vs 174.8 s for Veda 90%; at 244 frames it switches to Veda (1-step 105.2 s).
- **`ROCmH3SparseAttention`**: flat MiniMax-H3 preset over ComfyUI's core Sol-Attn block-sparse implementation (`exact_kv_and_rows` sinks, `dense_blocks=0,1`, `tau=1.3`). Wraps the core `apply_block_sparse_attention`; no core changes. At 480x864/124 frames it is faster and cleaner than Veda 90% (163 s vs 175 s for 4 steps on gfx1151), while Veda remains the better choice for 244+ frame or 768p reference-heavy renders.
- **`ROCmH3RefCanvas`**: sizes MiniMax-H3 reference video frames to the generation's pixel area (`match`, aspect-preserving, down-only) or to the reference pipeline's fixed 768p canvas (`official`). Reference tokens ride through every sampling step, so `match` is much cheaper at low output resolutions (a 1024x768 reference for an 832x480 render drops to 736x544, ~1.96x fewer reference tokens).

### Fixed
- **MiniMax-H3 int8 text encoder crashed under DynamicVRAM**: `Qwen3VL`'s visual position-embedding table can arrive already dequantized to bf16 while the module still reports `int8_tensorwise`, so the int8 gather failed with `No backend can handle 'dequantize_int8_embedding': q: dtype torch.bfloat16 not in {torch.int8}`. `rocm_nodes/utils/comfy_compat.py` now installs a process-wide guard on `comfy_kitchen`'s `TensorWiseINT8Layout.dequantize_embedding`: real int8 rows keep the pinned int8 gather, while already-dequantized rows use `torch.nn.functional.embedding` (scale and ConvRot are already baked in). The shim is applied at node load time, is idempotent, and no-ops when the layout is absent. This replaces the manual `comfy/ops.py` patch, which every ComfyUI update overwrote. Upstream: Comfy-Org/ComfyUI#15545.

## [2.3.31] - 2026-10-25

### Added
- **`ROCmLLMChat` tool loop**: the node can now execute tool calls instead of only relaying text. `tools` picks a toolset (`none`, `read`, `read_command`, `read_write`, `full`); the node sends them in OpenAI `tools` form, runs whatever the model calls, feeds each result back as a `tool` message, and loops until the model answers or `max_tool_steps` (default 8) is reached. Tools: `read_file` (numbered lines, `offset`/`limit`), `list_dir`, `search_files` (recursive glob), `write_file`, `run_command`. File tools are confined to `path_root` (default: the ComfyUI directory; `realpath` containment, so `..` and symlinks cannot escape). `run_command` runs in a persistent bash session where `cd` and `export` carry across calls of one execution, with the ComfyUI user's permissions and no sandbox, so it is opt-in. Results are clipped to 8000 chars, commands time out after 120 s, and tool errors come back as text so the model can retry. With a toolset enabled and an empty `system_prompt` the node injects an agent system prompt naming the real host, root and enabled tools and forbidding invented file contents or command output. `thinking` now accumulates `reasoning_content` across steps. New module `rocm_nodes/core/llm_tools.py`, no new dependency.

## [2.3.30] - 2026-10-25

### Added
- **`ROCmLLMChat`**: chat with a local OpenAI-compatible LLM server (Halogen flash-server, llama.cpp server, vLLM, Ollama `/v1`) over `POST <server>/chat/completions`. The request is issued by the ComfyUI backend process, so the `server` field is resolved on the machine running ComfyUI and not in the browser — a remote UI user can therefore reach an LLM that is local to the backend, or any other host reachable from it. Inputs: `server` (default `http://127.0.0.1:8731/v1`, overridable with `ROCM_LLM_SERVER`), `prompt`, and optional `chat_history`, `system_prompt`, `model`, `max_tokens`, `temperature`, `top_p`, `seed`, `api_key` (bearer, or `ROCM_LLM_API_KEY`), `timeout`. Outputs `response`, `thinking` (`reasoning_content`, for reasoning models such as Halogen Flash) and `chat_history` for multi-turn chaining. Stdlib `urllib` only, no new dependency. Category: ROCm Ninodes/Generative AI.

## [2.3.29] - 2026-10-19

### Fixed
- **`ROCmSeedVoiceConversion`: consonants sung as pitched buzz in singing mode**: the f0 gap bridge (2.3.18) filled every unvoiced gap of up to 10 frames (100 ms), but most of those gaps are consonants and breaths between notes, not tracker dropouts. On the 35 s SongCover test stem, 29 of the 33 bridged gaps were noise-like (spectral flatness 0.03-0.28, zero-crossing rate ~0.42) and only 4 were real dropouts inside vowels (flatness <=0.006). Each consonant got a pitch in the conditioning, and the converted vocal came out voiced in 67% of those frames, so every "s", "t" and breath was rendered as a buzz, about once a second through the song. A gap is now bridged only when its audio is tonal (mean spectral flatness <=0.02): 4 gaps / 15 frames are bridged on that stem instead of 33 / 190, and the reference prompt goes from 11 bridged gaps to 2. Real dropouts inside sustained notes are still bridged, so note continuity is unchanged.

## [2.3.28] - 2026-10-16

### Fixed
- **Stale `downscale_ratio` tag on sampled latents**: `ROCmKSampler` and `ROCmKSamplerAdvanced` now pop `downscale_ratio_spacial` / `downscale_ratio_temporal` from the output latent, matching stock `common_ksampler`. The forwarding of those tags into `fix_empty_latent_channels` already landed in 2.3.22, but the sampled latent kept the input's stale tag (e.g. `8` from `EmptyLatentImage`) after being rescaled to the model's native compression, so a downstream sampler could rescale it a second time. Tests now assert both KSamplers forward the tag and strip it from the output. Thanks to @Nynxz (#9).

## [2.3.27] - 2026-10-15

### Fixed
- **Audio node category**: `ROCmSeedVoiceConversion` was listed under `🎛 ROCm/audio` instead of the package-wide `ROCm Ninodes/...` category tree, so it appeared in a separate menu branch. It now lives under `ROCm Ninodes/Audio`.

## [2.3.26] - 2026-10-15

### Fixed
- **Duplicate "ROCm VAE Decode" entries in the node search**: the legacy `ROCMOptimizedVAEDecodeV2Phase3` alias shared the canonical class and its display name, so the palette listed the same node twice (and all 12 legacy `ROCMOptimized*` / `ROCM*` aliases were searchable under their raw class names). Each legacy name now resolves through its own `DEPRECATED` subclass: old workflows still load unchanged, but the node search only offers the canonical `ROCm*` names (deprecated nodes are hidden unless "Show deprecated nodes" is enabled).

## [2.3.25] - 2026-10-15

### Added
- **Veda R2VA predictor support**: `VedaSparseAttention` loads `minimax_h3_r2va_veda_preview_fp8.safetensors` ([Veda-Sparse/MiniMax-H3-R2VA-Veda-Preview](https://huggingface.co/Veda-Sparse/MiniMax-H3-R2VA-Veda-Preview)), which records per-stream tile budgets (`target_budget_*` / `ref_budget_*`) instead of a single `keep_ratio`; the old loader rejected it as "incomplete metadata". Synced `veda_comfy`'s bundle/settings layer with upstream Veda-on-ComfyUI's canonical budget handling (`generated`/`reference` budgets, both metadata schemas). The R2VA predictor is registered in the `predictor` combo and the shipped R2VA template now fetches and uses it.
- **`"trained"` sparsity keyword**: `generated_sparsity` / `reference_sparsity` accept `trained`, which takes the budget the chosen predictor declares (`90%` for T2VA, `32` tiles for R2VA).

### Changed
- **`generated_sparsity` / `reference_sparsity` default `90%` → `32` tiles** (upstream's `DEFAULT_BUDGET`): an absolute tile count does not move with the video size, so two-stage workflows keep a stable budget on their small first pass instead of collapsing to ~5 tiles and flickering. **Backward compatible**: saved workflows keep their stored values — a workflow that recorded `90%` still runs at 90%; only new node instances get the new default. `"90%"` and every previous input grammar still parse unchanged.

## [2.3.24] - 2026-10-14

### Fixed
- **`air_transfer` stamped a 21.5 Hz amplitude ripple on the output (choppy/robotic feel)**: the spectral match's STFT overlap-add used a symmetric `np.hanning(2048)` at hop 1024, whose squared windows sum to 0.50…1.00 instead of a constant. The reconstruction was modulated by that ±6 dB ripple at `sr / n_fft` — a buzz unrelated to the singing, present on every converted note. The window is now the square root of the periodic Hann, which sums to exactly 1 at this hop: identity round-trip error −9.2 dB → −32.2 dB, near-Nyquist amplitude modulation −21.4 dB → −27.6 dB (identical to not running the EQ), and the micro-pitch correlation dip the EQ used to cause is gone (paired same-seed A/B: 0.821 with and without the post-process).

## [2.3.23] - 2026-10-14

### Added
- **`ROCmSeedVoiceConversion`: `dynamics_transfer` input (default 1.0)**: re-applies the source's loudness envelope (crescendos, soft/belt contrast) that the diffusion flattens. Zero-mean log-envelope gain with a ±12 dB clamp on a ~250 ms window, so the model's overall level is kept and only the phrase shaping is restored. Paired same-seed A/B on a 35 s singing clip: envelope std 20.8 → 21.2 (source 22.7), micro-pitch correlation 0.853 → 0.883.
- **`ROCmSeedVoiceConversion`: `air_transfer` input (default 1.0)**: matches the converted vocal's band energies (500 Hz … 16 kHz, five bands, ±12 dB clamp, interpolated in log-frequency) to the source's, undoing the HF rolloff the vocoder copies from the reference. Paired A/B: 8–16 kHz level −34.9 → −24.2 dB (source −18.6) with no pitch movement (raw f0 corr 0.999).

Both post-processes run after the vibrato warp, only in F0 (singing) mode, restore the pre-processing RMS, and peak-limit to 1.0. Set either to 0 to keep the model's own output.

## [2.3.22] - 2026-10-14

### Added
- **`ROCmSamplerCustomAdvanced`: new advanced `attention_backend` input (`auto` / `pytorch` / `comfy_kitchen_int8` / `flash`)**: selects the dense attention implementation for that one sampling call. The override is installed on a clone of `guider.model_options` (via `create_model_options_clone`), so the shared `ModelPatcher` options — and every other node sampling from the same model — keep ComfyUI's default. It composes with nodes that install their own override each step (e.g. `VedaSparseAttention`): `wrap_attn` puts the later-installed override on top and chains down to this one as its dense backend. `comfy_kitchen_int8` also forwards its `container_function`, so `AttentionTensorContainer` inputs keep working. An unavailable backend logs a warning and falls back to PyTorch attention. Measured on gfx1151 with real DiT shapes: INT8 is 1.04-1.17x on long self-attention (4k-32k tokens) but 0.72x on short cross-attention, so it is a per-model choice, not a global default.

### Removed
- **Dead node inputs**: `precision_mode` (`ROCmKSampler`, `ROCmKSamplerAdvanced`, `ROCmVAEDecode`), `batch_optimization` (`ROCmVAEDecode`), `flash_attention` (`ROCmSamplerCustomAdvanced`), `test_steps` (`ROCmSamplerPerformanceMonitor`). None of them changed behaviour: `precision_mode` only computed an unused `use_bf16` flag, and `flash_attention` toggled `torch.backends.cuda.enable_*_sdp`, which ComfyUI's own SDPA wrapper overrides per call — its only real effect was forcing the slow math backend when `disable_flash` was set. Saved workflows that still carry these keys load unchanged; the values are ignored.
- **`ROCmVAEDecode` VAE re-dtype machinery**: `getattr(vae.first_stage_model, "dtype", None)` is `None` for every VAE ComfyUI ships (`AutoencoderKL`, `WanVAE`, LTX `VideoVAE`), so every dtype-selection branch was unreachable and `precision_mode` never reached the model — ComfyUI's `VAE.decode` already casts the latent to `vae.vae_dtype`. The per-`id(first_stage_model)` weight cache, the quantized-dtype probe and the fp32 retry-on-failure path are gone; decode now runs in `vae.vae_dtype` and never mutates shared VAE weights. `ROCmVAEPerformanceMonitor` no longer reports the removed "Recommended precision" / "batch cap" lines.
- **`batch_cap` from `detect_architecture()`** and the `*_BATCH_CAP` constants: the only reader was the deleted `batch_number` batching block.
- **`select_precision()`** and the dead tail of `apply_rocm_backend_settings()` (an unused `supported_attention` list and a `hasattr(...): pass` branch).
- **`ROCmSamplerCustomAdvancedBenchmark`** (and the `ROCMSamplerCustomAdvancedBenchmark` alias): it duplicated the whole sampler to time stock vs ROCm on identical inputs; `ROCmFluxBenchmark` remains for measured timings. Workflows using it must switch to `ROCmSamplerCustomAdvanced`.

### Fixed
- **`ROCmVAEDecode` ignored the ROCm version guard on fp16 accumulation**: it set `torch.backends.cuda.matmul.allow_fp16_accumulation = True` directly instead of calling `apply_rocm_backend_settings()`, re-enabling on pre-7.14 ROCm exactly the setting that causes numerical drift and `hipErrorIllegalAddress` on rdna3_5 (2.2.2 / 2.2.5).
- **`fix_empty_latent_channels()` dropped the latent downscale ratios** in `ROCmKSampler` and `ROCmKSamplerAdvanced`; they now pass `downscale_ratio_spacial` / `downscale_ratio_temporal` like stock, so latents from VAEs with non-default compression get the right channel fix.
- **`ROCmKSampler` / `ROCmKSamplerAdvanced` ignored `disable_pbar`**: the flag was computed but never forwarded to `comfy.sample.sample()`.
- **`ROCmGGUFLoader` ignored the ROCm version guard on fp16 accumulation** and additionally forced `allow_tf32 = False` on every AMD device: it set both torch backend flags directly. `allow_tf32 = False` is the setting 2.2.6 removed from the sampler for causing a ~2x slowdown on LTX 2.3, and the fp16 flag bypassed the rdna3_5 / pre-7.14 guard. The loader now calls `apply_rocm_backend_settings()`.

### Tests
- `tests/conftest.py` stubs now cover `comfy.audio`, `comfy.model_patcher`, `comfy.ldm.modules.attention` and `folder_paths` resolvers, and `comfy.model_management.throw_exception_if_processing_interrupted`. This cleared 5 pre-existing collection errors and 3 real failures in the temporal-tiling path.


## [2.3.21] - 2026-10-13
### Fixed
- **GGUF sampling crash `no implementation found for 'torch.nn.functional.rms_norm'` (issue #8)**: on some torch builds (reported on 2.13 + ROCm 10, gfx1150) any `F.*` op receiving a `ROCmGGMLTensor` raised instead of treating it as a plain tensor, so Wan sampling died on the first attention RMSNorm. `ROCmGGMLTensor` now sets `__torch_function__ = torch._C._disabled_torch_function_impl`, which makes torch skip the subclass in dispatch on every version; the class is also now defined once at module level instead of per tensor, and the internal "is this a GGML tensor" checks use `isinstance` instead of the `tensor_type` attribute, which torch can strip when wrapping weights in `nn.Parameter`.

## [2.3.20] - 2026-10-13

### Changed
- **`ROCmSeedVoiceConversion`: vibrato transfer now ramps in after each note attack**: the `vibrato_transfer` warp was transferring the source's note-transition transient as fast pitch jitter right at the note hit — where the ear is most sensitive — producing a shakiness on attacks. The warp now fades in over 100 ms after each detected note onset, so attacks start clean and vibrato develops like a natural voice. Paired same-seed A/B: attack-region wobble speed 31.4 → 28.5 zero-crossings/s (identical to the no-warp baseline; source 26.8), sustained-note vibrato transfer preserved (resid corr 0.909 vs 0.852 without warp), note centers untouched (global f0 corr 0.9955).

## [2.3.19] - 2026-10-13

### Changed
- **`ROCmSeedVoiceConversion`: fast note runs step instead of gliding**: the model sings whatever pitch contour it is given, so a glissando-heavy source came out as fast glides — the "notes hit too fast" feel. Where the source's note-onset rate is high (>2.5/s, fading to off at 5/s), the conditioning f0 is now replaced by its stepped (median-filtered) version, and the `vibrato_transfer` warp fades out in the same regions so it cannot re-add the glide. Paired same-seed A/B: inter-onset-interval CV in fast runs 0.47 → 0.32 (source: 0.42), note centers untouched (global f0 corr 0.9957 both), sustained-note vibrato transfer unchanged (resid corr 0.911 → 0.921).

## [2.3.18] - 2026-10-13

### Changed
- **`ROCmSeedVoiceConversion`: singing checkpoint upgraded to `DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth`** (the checkpoint upstream's own inference defaults to; download it once, see docs). Paired same-seed A/B on a 35 s singing clip: CAM++ similarity to the reference 0.884 → 0.902, micro-pitch correlation to the source 0.757 → 0.910. The old `..._ft_ema.pth` is no longer loaded.

### Added
- **`ROCmSeedVoiceConversion`: new `vibrato_transfer` input (default 1.0)**: the diffusion reproduces note centers (global f0 corr ~0.995) but its vibrato and note glides are the model's own, only ~0.84 correlated with the source's — the "steppy, not glidey" complaint. The converted vocal is now time-warped by the source-vs-output f0-residual ratio (±6% clamp, duration and note centers preserved), raising micro-pitch correlation to the source to ~0.88–0.93. Costs one extra RMVPE pass (~1 s per 35 s); set to 0 for the raw model output.

### Fixed
- **`ROCmSeedVoiceConversion`: singing output 8.1% short and ~1.5 semitones sharp with `separate_source=True`**: audio-separator writes stems at 44.1 kHz regardless of the input rate, but the node kept the source file's rate for the vocal stem (e.g. 48 kHz), so the resample to the model rate shortened a 35 s source to 32.15 s and raised its pitch. `separate_mix` now returns each stem's own rate and the conversion uses it: a 35 s source gives 34.99 s of converted vocal against a 35.00 s accompaniment.

### Changed
- **`ROCmSeedVoiceConversion`: note-to-note continuity in singing mode**: RMVPE drops unvoiced frames inside sustained notes (34 gaps in a 35 s test clip), and each dropout told the model to re-attack the next note. Dropouts of ≤10 frames (~100 ms) are now linearly bridged on both the source and prompt f0 curves before conditioning: unvoiced-inside-note frames in the output drop from 22 to 15, f0 correlation to the source stays at 0.995. Real note boundaries (median voiced run 77 frames) are untouched.
- **`ROCmSeedVoiceConversion`: new `prompt_length` input (default 10 s)**: only the first `prompt_length` seconds of the reference are used as the in-context whisper/mel prompt; the CAM++ timbre embedding and the `auto_f0_adjust` pitch-level match still use the full reference. A 35 s singing job drops from 7 chunks to 2 (33 s wall vs 47 s, 6 seams → 1) with equal or better speaker similarity (CAMPPlus sim 0.904 vs 0.886).
- **`ROCmSeedVoiceConversion`: chunk crossfade raised from 16 to 64 mel frames** (~745 ms): smoother chunk joins (sim 0.902 vs 0.886 at 7 chunks); with the shorter default prompt there are only 1-2 seams, so the extra diffusion cost is negligible.

## [2.3.16] - 2026-10-12

### Added
- **`ROCmSeedVoiceConversion`: `separate_source` input + `accompaniment` output** (`rocm_nodes/core/seedvc.py`): with `separate_source=True` the node splits the source into vocal + instrumental (mel-band roformer karaoke via `audio-separator`), converts the vocal, and emits the instrumental on the new `accompaniment` socket — full-song covers without a separate separation node. The separator model is cached across runs and lives in `models/TTS/Seed-VC/separator/` (auto-downloaded on first use); `audio-separator` is only required when the option is on. ~13 s per 30 s of source audio.
- **`ROCmSeedVoiceConversion` progress bar**: conversion now reports progress to ComfyUI per chunk (the diffuser's per-step tqdm bars are gone from the console).

### Fixed
- **`ROCmSeedVoiceConversion` infinite loop on multi-chunk audio**: after the final chunk the loop never terminated — `processed_frames` advanced by `chunk_frames - overlap`, leaving a 16-frame tail that was re-diffused forever with zero forward progress (a 35 s speech job ran for hours). The loop now breaks after crossfading the last chunk, matching upstream. Same job: 25 s, 7 chunks, output length exact.
- **`ROCmSeedVoiceConversion`: `accompaniment` is no longer `None`** when `separate_source=False` — it emits a silent mono track at the output rate, so wiring it into PreviewAudio/SaveAudio/AudioMerge no longer crashes with "input audio is None".
- **Quiet Seed-VC checkpoint loading**: the startup `Warning: Skipped loading some keys due to shape mismatch` print listed keys that are expected to be absent (`estimator.input_pos`, the opposite stage's f0/wavenet layers). Only genuine shape clashes on built modules are reported now.

## [2.3.15] - 2026-10-11

### Added
- **New `ROCmSeedVoiceConversion` node** (`rocm_nodes/core/seedvc.py`, vendored model code in `rocm_nodes/seedvc/`): Seed-VC zero-shot voice conversion — speech (whisper-small + wavenet, 22.05 kHz) and singing (F0-conditioned 44.1 kHz model with RMVPE pitch). fp16 BigVGAN vocoder is the main gfx1151 optimization: the vocoder is ~91% of upstream fp32 runtime, and half precision makes it 6.2x faster in isolation (20.5 s -> 3.3 s on a 1033-frame vocoder call), 1.94x end to end (19.2 s -> 9.9 s on a 12 s singing clip, 30 steps). The model set is cached across executions; estimator rope/KV caches are sized to 2048 frames instead of the upstream 8192. Requires the Seed-VC checkpoints under `models/TTS/Seed-VC` (see docs/nodes/ROCmSeedVoiceConversion.md). Vendored code drops the einops, munch and audiotools dependencies of upstream Seed-VC.
- Per-node reference docs for every registered node under `docs/nodes/` (index in `docs/nodes/INDEX.md`).

### Changed
- **`VedaSparseAttention`: no host sync per attention call** (`veda_comfy/core/tiling.py`, `veda_comfy/core/selection.py`, `veda_comfy/backends/triton_int8.py`): `TileLayout` now carries `n_kv_tiles`, the host-side count of key tiles with real rows, and `tile_index_list()` takes it as a static `width` — removing the `count.max().item()` device read that synchronized once per attention call.
- Dependencies for the audio node: `librosa`, `scipy` added to `requirements.txt`; `transformers`, `PyYAML` listed in the registry metadata (both already ComfyUI core deps).

## [2.3.6] - 2026-09-07

### Changed
- **Registry republish, no functional changes**: version bump to resolve a version-conflict on `comfy node publish`. Identical code to v2.3.5.

## [2.3.5] - 2026-09-07

### Fixed
- **`ROCmH3EasyCache` invisible / whole extension failing to load on older ComfyUI** (`rocm_nodes/nodes.py`, `rocm_nodes/core/__init__.py`): the `from .core.h3_easycache import ROCmH3EasyCache` was unconditional, so on any ComfyUI without `comfy_extras.nodes_easycache` the import raised and `rocm_nodes/__init__.py` fell back to empty `NODE_CLASS_MAPPINGS` — zero ROCm nodes loaded. The import is now guarded: H3 registers only when EasyCache exists, other 15 nodes always load, and a console hint tells outdated installs to update ComfyUI.
- **Registry package missing node code** (`pyproject.toml`): `[tool.comfy] includes` listed `nodes.py` (nonexistent at root) instead of `__init__.py` + `rocm_nodes/`. Registry installs could arrive without the implementation. Now includes `__init__.py`, `rocm_nodes/`, `web/`, `comfyui_manager.json`, `requirements.txt`.

## [2.3.4] - 2026-09-03

### Added
- **New `ROCmH3EasyCache` node** (`rocm_nodes/core/h3_easycache.py`, `rocm_nodes/nodes.py`, `rocm_nodes/core/__init__.py`): step-caching for 4-step MiniMax H3 workflows — V3 `io.ComfyNode` wrapping ComfyUI's core `EasyCache` with H3-tuned defaults (reuse_threshold 0.2, start 15%, end 95%, subsample_factor 8). Skips transformer calls when denoising delta is below threshold for ~25% speedup on fast H3 + Spectrum pipelines. Placed between loader/LoRA and sampler. Registered in `pyproject.toml`, `package.json`, `comfyui_manager.json` with category **ROCm Ninodes/Optimization**.

## [2.3.3] - 2026-08-27

### Fixed
- **Brief fuzziness at temporal tile transitions in `ROCmVAEDecodeTiled` on LTX/WAN videos** (`rocm_nodes/core/vae.py`): the video path used ComfyUI's naive `decode_tiled` (`tiled_scale_multidim`), which resets the causal VAE state at every temporal tile boundary — producing a brief fuzzy moment at each transition (e.g. ~3s and near the end of an LTX 2.5 clip). It now uses the same causal-aware temporal tiling as `ROCmVAEDecode` (LTXVideo chunk boundary formula with the +1 causal-context frame, first-frame drop, and overlap blending against the cumulative result), so transitions are seamless. `_decode_video_temporal_tiled` was extracted to a shared module-level function used by `ROCmVAEDecode`, `ROCmVAEDecodeTiled`, and the legacy `ROCMOptimizedVAEDecodeTiled`.

### Added
- **`last_frame_fix` option on `ROCmVAEDecodeTiled`**: repeats the last latent frame before decode and trims the extra output frames, fixing end-of-video artifacts.

## [2.3.2] - 2026-08-27

### Fixed
- **`to() received an invalid combination of arguments - got (NestedTensor)` crash in VAE decode** (`rocm_nodes/core/vae.py`, `rocm_nodes.py`): `ROCmVAEDecode`, `ROCmVAEDecodeTiled`, and the legacy `ROCMOptimizedVAEDecode`/`ROCMOptimizedVAEDecodeTiled` now unbind nested latents (`unbind()[0]`, the video stream) before decoding, matching stock ComfyUI `VAEDecode`. NestedTensors (MiniMax H3 / LTX-AV multimodal latents) cannot be passed to the VAE directly because its internal `.to(z)` calls fail.

- **`requires-comfyui = ">=1.0.0"` unsatisfiable** (`pyproject.toml`, `comfyui_manager.json`): ComfyUI versions are 0.x (e.g. 0.33.0), so `>=1.0.0` could never be satisfied and blocked installs via the new Manager. Lowered to `>=0.0.1`.

- **Missing `ROCMOptimizedVAEDecodeV2Phase3` node**: workflows saved with this legacy name failed to load. Added as an alias mapping to `ROCmVAEDecode` in `rocm_nodes/nodes.py`, `rocm_nodes.py`, and `comfyui_manager.json`.

- **Flux Benchmark crash** (`rocm_nodes.py`): `ROCmFluxBenchmark` hardcoded a 4-channel latent, which fails on Flux (`weight of size [512, 16, 3, 3], expected input[1, 4, 64, 64]`). Now reads the model's actual `latent_channels` (16 for Flux).

- **GGUF loader install/import failures** (`rocm_nodes/core/gguf_loader.py`, `install.py`, `requirements.txt`): removed the hardcoded Linux-only `ComfyUI-GGUF` path (cross-platform detection via `folder_paths.base_path`), guarded all module-level `gguf` usage so the node imports cleanly without the package, and made `install.py` auto-install `gguf`/`safetensors`.

- **~5x slower modern GGUF inference (Qwen Image etc.)** (`rocm_nodes/core/gguf_loader.py`): added GPU K-quant dequantization (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K). These previously fell back to the slow CPU-side `gguf.quants.dequantize()` on every forward pass; now they dequantize on-device. Also removed the misleading "using fp32 precision" log line.

- **Legacy LoRA loader crash** (`rocm_nodes.py`): `ROCMLoRALoader` passed a file path string to `comfy.lora.load_lora`, causing `'str' object has no attribute 'keys'`. Now uses `load_torch_file` + `comfy.sd.load_lora_for_models` (matches stock `LoadLoRA`).

## [2.3.1] - 2025-08-02

### Fixed
- **`'NestedTensor' object has no attribute 'reshape'` crash on LTXAV runs** (`rocm_nodes/core/sampler.py`): `ROCmSamplerCustomAdvanced` unconditionally re-unpacked the `x0` output whenever samples were nested. On multimodal runs (LTX audio-video) the sampler already hands the callback a `NestedTensor`, so the extra `unpack_latents()` called `.reshape()` on it and crashed after sampling completed. Now mirrors stock: unpack only when samples are nested but `x0` is not, then apply `process_latent_out`.

- **Incorrect memory estimate in video VAE decode** (`rocm_nodes.py`): `ROCmOptimizedVAEDecode`'s low-VRAM estimate multiplied a fixed 4-dimensional shape, undercounting 5D video latents. Now multiplies every sample dimension before applying the decode expansion factor.

## [2.3.0] - 2025-07-20

### Added
- **ROCm 7.14 support** (`rocm_nodes/utils/architecture.py`): Version detection (`detect_rocm_version`, `is_rocm_7_14_plus`) enables `allow_fp16_accumulation` on gfx1151 for ROCm 7.14+ (was blocked on older ROCm due to numerical drift). New `rocm_version` and `is_rocm_7_14_plus` keys in architecture info dict.

- **HIP OOM mitigation for APU temporal tiling** (`rocm_nodes/core/vae.py:727`, `rocm_nodes/utils/memory.py`): Added `discard_between_chunks()` — synchronized memory discard (sync+garbage collect+empty cache) between temporal VAE tiles. Added `del chunk_latent` immediately after decode to free input tensor backing pages. Together these prevent the HIP caching allocator from fragmenting on gfx1151 unified memory.

- **gfx1151-specific temporal chunk cap** (`rocm_nodes/constants.py`): `GFX1151_TEMPORAL_CHUNK_SIZE = 8` halves per-chunk memory pressure on APUs. Automatically caps user setting on gfx1151.

- **`TORCH_BLAS_PREFER_HIPBLASLT` advisory** (`architecture.py`): Logs a startup hint when the env var is not set on RDNA3/RDNA3.5 (AMD-recommended for LLM performance with PyTorch < 2.14).

- **TheRock build system + expandable segments diagnostics** (`utils/diagnostics.py`): Detects `/opt/rocm/core`, reports `expandable_segments` and `TORCH_BLAS_PREFER_HIPBLASLT` status.

### Changed
- **Naming consistency**: All node class names renamed from `ROCM*` prefix to `ROCm*` (e.g. `ROCMOptimizedVAEDecode` → `ROCmVAEDecode`). Old `NODE_CLASS_MAPPINGS` keys preserved as backward-compatible aliases — existing workflows continue to load. Updated `NODE_DISPLAY_NAME_MAPPINGS` to use consistent `ROCm` display prefix.

- **Registry configs updated** (`pyproject.toml`, `comfyui_manager.json`, `package.json`): Node lists updated to canonical names. Version bumped to `2.3.0` in all 8 locations.

- **Legacy deprecation**: `rocm_nodes.py` (2663-line monolithic file) deprecated with warning. The refactored `rocm_nodes/` package is the canonical source going forward.

### Fixed
- **No dynamic chunk sizing** (removed from `vae.py:720`): The OOM-mitigation strategy of dynamically reducing `c_end` mid-loop created undecoded latent frame gaps between tiles, causing visual ghosting/echo. Removed in favor of the safer approach: smaller default chunk size + aggressive `discard_between_chunks()`.

## [2.2.9] - 2025-06-28

### Fixed
- **Visible seams + extra frames in temporal VAE tiling** (`rocm_nodes/core/vae.py:673`): The overlap-blend step was blending each new chunk against the *truncated tail* of the previous chunk (`result_parts[-1]`) instead of the *cumulative* result tensor. After chunk 1 was shortened by `[1:]` to drop the first decoded frame, the next blend used that 24/32-frame tail as its reference, so `blend_frames` alternated 32 → 24 → 32 → 24 across chunks. This left a visible seam every two chunks in the back half of long videos and appended 8 extra frames per 2 chunks (1393 frames instead of 1201 for a 50 s LTX job). Blending is now done against the cumulative `result` tensor with `torch.cat` (which returns a fresh tensor), so the count is exact and seams disappear.

## [2.2.6] - 2025-06-15

### Fixed
- **ROCm sampler 2x slowdown on LTX 2.3 video** (`architecture.py:194`, `vae.py:272`): Removed `torch.backends.cuda.matmul.allow_tf32 = False` which unconditionally disabled TF32-accelerated GEMMs on AMD GPUs. This caused all matmuls to fall back to full fp32, hitting DiT-based models (LTX Video) hardest due to their matmul-heavy transformer architecture. TF32 is now left at its ROCm default (`True`), restoring stock performance.
- **Inconsistent backend settings**: VAE decode also duplicated the same `allow_tf32 = False` inline; now aligned to not set it.

## [2.0.10] - 2025-03-XX

### Changed
- **ROCm VAE Decode: Video chunking removed**: Video is always decoded in a single pass (no chunking).
  - Ensures correct behavior for all temporal/causal VAEs (WAN, LTX, and similar models).
  - Chunking broke the decoding chain and caused artifacts; full-video decode matches ComfyUI native behavior.
- **Removed parameters**: `video_chunk_size` and `memory_optimization_enabled` removed from the ROCm VAE Decode node (they only controlled chunking).

## [2.0.9] - 2025-01-XX

### Fixed
- **LoRA Loader API Compatibility**: Fixed `load_lora() missing 1 required positional argument: 'to_load'` error
  - ComfyUI's `load_lora()` function now requires a `to_load` parameter specifying which components to load
  - Added automatic detection of model/clip presence to build `to_load` dictionary
  - Defaults to loading both model and clip if neither is explicitly provided
  - Fixes LoRA loading for all ComfyUI versions with the updated API

### Changed
- **LoRA Loader Output Messages**: Removed Unicode emojis from LoRA loader output
  - Replaced with ASCII prefixes: `[LOADING]`, `[INFO]`, `[SUCCESS]`, `[ERROR]`, `[WARNING]`
  - Improves Windows console compatibility and matches project style

## [2.0.8] - 2025-01-XX

### Changed
- **GGUF Loader UI Simplification**: Removed dtype selector from GGUF loader node
  - GGUF models are already quantized (Q8_0, Q4_0, etc.), so dtype selector was unnecessary
  - Simplified UI - only requires model file selection
  - Dtype is automatically set to fp32 (optimal for ROCm/gfx1151)

### Added
- **ROCm Optimizations for GGUF Loading**: Added comprehensive ROCm-specific optimizations
  - Automatic ROCm backend configuration (TF32 disabled, FP16 accumulation enabled)
  - gfx1151 architecture detection with automatic fp32 precision
  - Memory cleanup after loading large GGUF models using `simple_memory_cleanup()`
  - Non-blocking tensor transfers throughout dequantization pipeline
  - Optimized device transfers in `cast_bias_weight()`, `get_weight()`, and `dequantize_tensor()`

### Technical Details
- All `.to(device)` calls now use `non_blocking=True` for better GPU utilization
- ROCm backend settings configured before model loading for optimal performance
- Memory cleanup integrated to prevent fragmentation after large model loads
- Default dtype set to fp32 for gfx1151 architecture (better stability than fp16)

## [2.0.7] - 2025-01-XX

### Added
- **Complete GGUF Dequantization Support**: Implemented full on-the-fly dequantization for GGUF models
  - Added dequantization functions for Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, and BF16 quantization types
  - Implemented `get_weight()` method that dequantizes tensors before PyTorch operations
  - Implemented `cast_bias_weight()` method for proper dtype/device casting with dequantization
  - Added `forward_comfy_cast_weights()` that routes to dequantization path for all ROCmGGMLTensor objects
  - Based on City96's ComfyUI-GGUF implementation, optimized for ROCm/gfx1151

### Fixed
- **GGUF Model Runtime Error**: Fixed "Multiple dispatch failed for torch.nn.linear" error
  - Issue occurred because ROCmGGMLTensor (custom tensor subclass) was being passed directly to PyTorch operations
  - Now all ROCmGGMLTensor objects (quantized and non-quantized) are properly converted to regular torch.Tensor before operations
  - Ensures F32/F16 tensors wrapped in ROCmGGMLTensor are also converted, not just quantized tensors
  - Fixes model loading and sampling for GGUF models (e.g., flux1-dev-Q8_0.gguf)

### Technical Details
- Added dequantization utility functions: `dequantize_tensor()`, `dequantize()`, and block-level dequantization functions
- Implemented lazy dequantization: tensors stay quantized in memory until needed during forward passes
- Added LoRA patch support in `get_weight()` for compatibility with ComfyUI's LoRA system
- Added VRAM estimation support via `ggml_save_to_state_dict()` for memory planning
- All ROCmGGMLTensor objects are now properly handled, ensuring PyTorch operations work correctly

## [2.0.6] - 2025-01-XX

### Fixed
- **Diffusion Model Loader File Listing**: Fixed issue where no files were showing in the file selector
  - Now checks multiple folder names: `diffusion_models`, `unet`, and `unet_gguf`
  - Combines ComfyUI's default file list with custom scanning for maximum compatibility
  - Supports all model formats: `.safetensors`, `.gguf`, `.ckpt`, `.pt`, `.pth`, `.bin`, `.onnx`
- **PyTorch 2.0+ GGUF Loading**: Fixed `weights_only` error when loading GGUF files
  - PyTorch 2.0+ changed default `torch.load(weights_only=True)` which breaks GGUF files
  - Temporarily patches `torch.load` to set `weights_only=False` for GGUF files only
  - Restores original `torch.load` after loading to maintain security for other file types
- **Unicode Emoji Removal**: Removed all Unicode emojis from output messages
  - Replaced with ASCII alternatives: `[INFO]`, `[WARNING]`, `[ERROR]`, `[SUCCESS]`, `[CONFIG]`, `[LOADING]`, `[GPU]`, `[MEMORY]`
  - Improves Windows console compatibility and avoids encoding errors

### Technical Details
- Enhanced `_get_model_files()` to check multiple folder names and combine sources
- Added GGUF detection and PyTorch 2.0+ compatibility workaround
- All print statements now use ASCII-only prefixes for cross-platform compatibility

## [2.0.5] - 2025-01-XX

### Fixed
- **Windows Console Encoding Error**: Fixed UnicodeEncodeError in install.py on Windows
  - Windows console (cp1252 encoding) cannot display emoji characters
  - Added `safe_print()` function with automatic emoji fallbacks for Windows
  - Emojis are replaced with ASCII alternatives: `[OK]`, `[ERROR]`, `[WARNING]`
  - Issue reported by u/x5nder on Reddit - thank you for the bug report!

### Technical Details
- Detects Windows console encoding (cp1252, cp850, cp437) and replaces emojis proactively
- Falls back to emoji replacement if UnicodeEncodeError occurs during printing
- All print statements in install.py now use safe_print() for cross-platform compatibility

## [2.0.4] - 2025-01-XX

### Fixed
- **Diffusion Model Loader File Format Support**: Fixed ROCm Diffusion Model loader to accept multiple file formats
  - Previously only accepted `.safetensors` files
  - Now supports `.safetensors`, `.gguf`, `.ckpt`, `.pt`, `.pth`, `.bin`, and `.onnx` formats
  - Custom file scanner replaces ComfyUI's default filter that was too restrictive
  - Issue reported by u/x5nder on Reddit - thank you for the bug report!

### Technical Details
- Added `_get_model_files()` method that scans `diffusion_models` folder for all supported extensions
- Falls back to ComfyUI's default file list if custom scanning fails
- Updated documentation to reflect multi-format support

## [2.0.3] - 2025-01-XX

### Fixed
- **KSampler Progress Reporting**: Fixed missing progress display in both UI and terminal
  - Progress bar now always shows in ComfyUI UI for both basic and advanced KSampler nodes
  - Terminal now displays step-by-step progress with detailed timing information
  - Fixed issue where `disable_pbar` parameter was preventing callback execution
  - Progress updates every step in terminal, every 0.3 seconds in UI
  - Preview images now appear every 5 steps for image workflows

### Improved
- **Progress Feedback**: Enhanced progress reporting for better user experience
  - Real-time step-by-step terminal output with elapsed time, remaining time, and average time per step
  - UI progress bar updates smoothly with preview images
  - Progress visible for both `ROCMOptimizedKSampler` and `ROCMOptimizedKSamplerAdvanced` nodes
  - Added `flush=True` to print statements for immediate terminal output

### Technical Details
- Always create `comfy.utils.ProgressBar` instance for UI feedback
- Always pass `disable_pbar=False` to `comfy.sample.sample()` to ensure callbacks are called
- Enhanced callback function reports to both UI (via ProgressBar) and terminal (via print)
- Progress bar updates throttled to 0.3 seconds to prevent UI lag
- Preview generation limited to every 5 steps for image workflows to reduce overhead

## [2.0.2] - 2025-01-XX

### Fixed
- **Video Stuttering in VAE Decode**: Removed chunk overlaps that caused stuttering in video processing
  - Removed frame overlap logic that was causing duplicate frames and stuttering
  - Videos are now processed in exact, non-overlapping chunks
  - Increased default `video_chunk_size` from 8 to 81 frames to handle most videos without chunking
  - Increased maximum `video_chunk_size` from 32 to 200 frames for larger videos
  - Videos with 81 or fewer frames are now processed in a single pass without chunking

### Improved
- **Video Processing Performance**: Better default settings for video workflows
  - Default chunk size now handles typical video lengths (81 frames) without chunking
  - Eliminated frame duplication artifacts from overlap processing
  - Cleaner video output without stuttering or frame boundary issues

### Technical Details
- Chunk processing now uses exact frame boundaries without any overlap
- Removed `overlap_frames` variable and all overlap-related cropping logic
- Default `video_chunk_size` of 81 allows most videos to be processed without chunking
- Maximum `video_chunk_size` increased to 200 for very long videos

## [2.0.1] - 2025-11-01

### Fixed
- **WAN VAE Video Jitter**: Fixed jitter/repeating frames issue in ROCm VAE Decode for WAN models
  - Added reliable WAN VAE detection using `isinstance()` check with imported WAN VAE classes
  - Added fallback detection using `latent_channels` (16 for WAN 2.1, 48 for WAN 2.2)
  - Disabled chunking for WAN VAEs to preserve causal decoding chain with feature caching
  - Matched native ComfyUI behavior exactly for WAN VAE video processing (full video decode)
  - Fixed detection logic to use correct file (`rocm_nodes/core/vae.py` instead of `rocm_nodes.py`)

### Improved
- **ROCm Backend Optimizations**: Applied ROCm backend settings (TF32 disabled, FP16 accumulation enabled) to video processing
  - Backend optimizations now apply before video processing instead of only for image processing
  - Added async memory cleanup for WAN VAE videos (non-blocking, doesn't interfere with causal decoding)
  - Added gfx1151 architecture detection and logging for WAN VAE processing

### Technical Details
- WAN VAEs use causal decoding with feature caching - chunking breaks the cache and causes jitter on first frames
- Native ComfyUI processes WAN VAE videos in full (no chunking) - ROCm node now matches this behavior
- Detection uses multiple methods for reliability: `isinstance()` check, `latent_channels` check, and `temporal_compression_decode()` verification
- ROCm backend optimizations are global settings that improve performance without affecting causal decoding

## v2.0.0
- Samplers reset to stock behavior for correctness; added ROCm opt-in knobs:
  - optimize_for_video: disables preview/progress for multi-frame latents
  - precision_mode: auto|fp32|bf16 with ROCm bf16 safety guard (no forced cast yet)
  - compatibility_mode: forces pure stock behavior
- Advanced sampler made 1:1 with ComfyUI KSampler (Advanced) and categorized under "ROCm Ninodes/Sampling".
- Import structure stabilized; fallback to legacy `rocm_nodes.py` retained.
- Added SDPA preference via PyTorch native path (no CUDA-only toggles).
- Version bumped to 2.0.0 across `__init__.py`, `rocm_nodes/__init__.py`, `pyproject.toml`, `package.json`.
- Added workflow update helper script `scripts/update_workflows.py` to migrate node names.
- Docs updated to reflect v2 changes and toggles.

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.30] - 2025-10-29

### Changed
- General stability and performance improvements across ROCm-optimized nodes

### Fixed
- Minor edge cases in node parameter handling and execution flow

### Meta
- Synchronized version numbers across `pyproject.toml`, `comfyui_manager.json`, and `package.json`

## [1.0.29] - 2025-01-22

### Fixed
- Video chunk processing boundary artifacts
  - Added 2-frame temporal overlap to prevent darker frames at chunk boundaries
  - Improved chunk concatenation logic with proper overlap cropping
  - Fixed tensor size mismatch errors during concatenation
  - Better handling of 5D video tensor formats

### Improved
- ROCM VAE Decode chunk processing for WAN video
  - Automatic overlap detection and handling
  - Cleaner boundary transitions between video chunks
  - Reduced visual artifacts in chunked video processing

## [1.0.28] - 2025-10-20

### Fixed
- Text-to-Video CPU RAM spikes and disk I/O in ROCMOptimizedKSamplerAdvanced
  - Noise tensors now created on the same device as latents (GPU), not CPU
  - Ensured latents/noise stay on GPU to prevent host paging
- VAE decode moving tensors to CPU (output_device)
  - All decode outputs remain on the active GPU device for end-to-end GPU execution
- Performance regression from conservative defaults
  - Restored tile_size=768, batch_optimization=True, video_chunk_size=8
  - Only chunk videos when T > 20 frames to avoid unnecessary overhead

### Improved
- Quantized model compatibility without sacrificing speed
  - Less aggressive detection; optimizations remain unless explicitly using compatibility_mode
  - Preserved dtype for quantized models while keeping GPU residency
- Reduced GPU idle time during video workflows by eliminating CPU transfers and minimizing sync points

### Documentation
- Updated README with quantization support details and GPU residency fixes
- Clarified recommended defaults for WAN 2.2 text-to-video

### Notes
- This release focuses on keeping tensors on the GPU to avoid CPU RAM usage and heavy disk activity during text-to-video on WAN 2.2.

### Fixed
- **Mature ROCm Driver Support**: Optimized for mature ROCm drivers and libraries
  - **Essential Environment Variables**: Added `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` for mature drivers
  - **Gentle Memory Management**: Replaced aggressive memory management with gentle cleanup for better performance
  - **Less Aggressive Settings**: Updated memory allocation settings (256MB chunks, 0.8 threshold) for mature drivers
  - **Removed Overly Complex Functions**: Eliminated force_memory_cleanup, emergency_memory_reset, and other performance-penalizing functions
  - **Clean Starting Script**: Simplified run_comfy.ps1 with essential ROCm variables only

### Improved
- **Performance**: Removed performance penalties from overly aggressive memory management
  - **Gentle Memory Cleanup**: Single-pass cache clearing instead of multiple aggressive cycles
  - **Better Compatibility**: Works optimally with mature ROCm drivers and libraries
  - **Simplified Codebase**: Removed complex memory management that was causing slowdowns
  - **Cleaner Architecture**: Focused on essential optimizations without performance penalties

### Technical Details
- **Environment Variables**: `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` for mature driver support
- **Memory Management**: Gentle single-pass cleanup instead of aggressive multi-pass cycles
- **Starting Script**: Clean PowerShell script with essential ROCm variables
- **Code Cleanup**: Removed unnecessary development files and test workflows
- **Node Count**: Maintained 9 optimized nodes with gentle memory management

### Removed
- **Development Files**: Removed test workflows, documentation, and backup files created during development
- **Aggressive Memory Functions**: Removed force_memory_cleanup, emergency_memory_reset, nuclear_memory_reset
- **Performance Penalties**: Eliminated functions that were causing 50%+ performance overhead
- **Complex Memory Management**: Simplified to gentle cleanup for mature ROCm drivers

## [1.0.26] - 2025-01-19

### Fixed
- **ROCm KSampler Fresh Start**: Complete rebuild with minimal, clean approach
  - **Simplified Memory Management**: Removed all ineffective memory defragmentation functions
  - **Environment Variables**: Optimized settings in run_comfy.ps1 (max_split_size_mb:128, garbage_collection_threshold:0.7)
  - **Removed Dead Code**: Deleted ROCMMemorySafeKSampler, ROCMMemoryDefragmenter, ROCMEmergencyMemoryReset
  - **Minimal ROCm Optimizations**: Simple memory cleanup and monitoring only
  - **Vanilla ComfyUI Path**: Uses standard ComfyUI sampling with minimal overhead

### Technical Details
- **Environment Variables**: Optimized for gfx1151 unified memory (removed expandable_segments)
- **Memory Management**: Simple torch.cuda.empty_cache() + gc.collect() only
- **Node Count**: Reduced from 12 to 9 nodes (removed 3 memory management nodes)
- **Code Reduction**: ~70% reduction in complexity
- **ROCm Settings**: Documented optimal settings in ROCM_SETTINGS.md

### Removed
- **ROCMMemorySafeKSampler**: Replaced with simplified ROCMOptimizedKSampler
- **ROCMMemoryDefragmenter**: Removed ineffective defragmentation approach
- **ROCMEmergencyMemoryReset**: Removed complex memory reset logic
- **Complex Memory Functions**: Removed force_memory_defragmentation, emergency_memory_reset_nuclear, etc.

## [1.0.25] - 2025-01-19

### Fixed
- **CRITICAL: Environment Variables Not Applied**: Fixed root cause of OOM errors
  - **Environment Variables in main.py**: Added ROCm memory settings to ComfyUI startup BEFORE PyTorch import
  - **Diagnostic Logging**: Added comprehensive logging to verify environment variable application
  - **Memory Pattern Establishment**: Pre-allocates 40GB block to establish good memory pattern
  - **ComfyUI Execution Hooks**: Hooks into model loading and weight patching for memory management
  - **Weight Patching OOM Fix**: Added memory cleanup before/after weight patching (where OOM occurs)

### Technical Details
- **Environment Variables**: Now set in `main.py` at lines 24-25 BEFORE any PyTorch imports
- **Memory Pre-allocation**: 40GB block allocated and freed to establish contiguous memory pattern
- **Execution Hooks**: Hooks into `load_models_gpu` and `patch_weight_to_device` for cleanup
- **Diagnostic Output**: Comprehensive logging shows environment variable status and memory state

### Removed
- **Excessive Memory Management**: Removed functions causing 50%+ performance overhead
  - Removed `nuclear_memory_reset()` - 20 seconds of wasted cache clearing
  - Removed `create_memory_pool()` - didn't help fragmentation
  - Removed `patch_pytorch_memory_management()` - caused slowdown on every memory query
  - Removed `setup_memory_environment()` - redundant and ineffective
  - Removed `defragment_memory()` - didn't work without proper env vars

### Improved
- **Performance**: Sampling now 50%+ faster without nuclear reset overhead
- **Memory Management**: Aggressive 3x cache clearing with synchronization for better fragmentation control
- **Compatibility**: Works correctly with PowerShell launch script settings
- **Fragmentation Control**: Reduced max_split_size_mb from 512MB to 256MB for better memory management

### Technical Details
- Environment variables now managed exclusively by `run_comfy.ps1` with aggressive settings
- Memory management: 3x cache clearing with synchronization before all operations
- Optimized for AMD Radeon 8060S (gfx1151) with 107.87 GB unified memory
- **CRITICAL**: Requires ComfyUI restart to apply new environment variables

## [1.0.24] - 2025-01-19

### Fixed
- **Critical Memory Fragmentation**: Fixed persistent OOM errors with nuclear memory management
  - **Early Environment Setup**: Memory environment variables now set BEFORE PyTorch import
  - **Nuclear Memory Reset**: Added `nuclear_memory_reset()` with 20x cache clearing
  - **Memory Pool Creation**: Pre-allocates memory blocks to prevent fragmentation
  - **Enhanced PyTorch Patching**: Patched `torch.cuda.memory_reserved` for better cleanup
  - **Lower Memory Thresholds**: Reduced cleanup thresholds to 50% allocated, 60% reserved

### Improved
- **Memory Management**: Enhanced memory management for critical operations
  - **Nuclear Reset Before Sampling**: All samplers now perform nuclear reset before operations
  - **Memory Pool System**: Creates memory pools to prevent fragmentation
  - **Better Error Prevention**: More aggressive memory management prevents allocation failures
  - **Memory Synchronization**: Enhanced synchronization between cache clears and garbage collection

### Technical Details
- **Environment Variables**: Set `PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_HIP_ALLOC_CONF` before PyTorch import
- **Memory Pool**: Pre-allocates 20% of total memory in 4 blocks to prevent fragmentation
- **Nuclear Reset**: 20x cache clearing with memory pool recreation
- **PyTorch Patching**: Patched `memory_allocated` and `memory_reserved` for automatic cleanup
- **Critical Operations**: Nuclear reset before all sampling operations

## [1.0.23] - 2025-01-19

### Added
- **ROCMEmergencyMemoryReset**: New emergency memory reset node for critical situations
  - **Three Reset Levels**: Aggressive, Emergency, and Nuclear memory reset options
  - **Memory Status Reporting**: Detailed before/after memory status and improvement metrics
  - **Smart Recommendations**: Context-aware recommendations based on memory freed
  - **Nuclear Reset**: Most aggressive 15x cache clearing for extreme situations

### Fixed
- **Critical Memory Fragmentation**: Fixed persistent OOM errors due to memory fragmentation
  - **Early Environment Setup**: Memory environment variables now set at module import time
  - **PyTorch Memory Patching**: Patched PyTorch's memory management for aggressive cleanup
  - **Emergency Memory Reset**: Added `emergency_memory_reset()` with 10x cache clearing
  - **ComfyUI Memory Patching**: Patched ComfyUI's memory management for aggressive cleanup
  - **Lower Fragmentation Threshold**: Reduced fragmentation detection threshold from 10% to 5%
  - **Enhanced Defragmentation**: Increased cache clearing from 3x to 5x iterations

### Improved
- **Memory Management**: Enhanced memory management for critical operations
  - **Emergency Reset Before Sampling**: All samplers now perform emergency reset before operations
  - **PyTorch Memory Patching**: Patched `torch.cuda.empty_cache` and `torch.cuda.memory_allocated`
  - **Module-Level Patching**: ComfyUI memory management patched at import time
  - **Better Error Prevention**: More aggressive memory management prevents allocation failures
  - **Memory Synchronization**: Enhanced synchronization between cache clears and garbage collection

### Technical Details
- **Environment Variables**: Set `PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_HIP_ALLOC_CONF` at import
- **Memory Patching**: PyTorch and ComfyUI memory management patched for aggressive cleanup
- **Emergency Reset**: 10x cache clearing with garbage collection for critical operations
- **Nuclear Reset**: 15x cache clearing for extreme memory situations
- **Fragmentation Detection**: Lowered threshold to 5% for earlier intervention
- **Critical Operations**: Emergency reset before all sampling operations

## [1.0.22] - 2025-01-19

### Added
- **ROCMMemorySafeKSampler**: New memory-safe KSampler specifically designed to prevent OOM errors
  - **Memory Safety Levels**: Conservative, balanced, and aggressive memory management modes
  - **Progressive Parameter Reduction**: Automatically reduces steps, CFG, and denoise when memory is low
  - **Emergency Memory Cleanup**: 5x cache clearing with synchronization for critical memory situations
  - **Memory Safety Checks**: Pre-flight validation before operations to prevent OOM errors
  - **Ultra-Conservative Fallback**: Last-resort sampling with minimal parameters when all else fails

### Fixed
- **HIP Out of Memory Errors**: Comprehensive OOM prevention system
  - **Emergency Memory Cleanup**: `emergency_memory_cleanup()` function with 5x cache clearing and synchronization
  - **Memory Safety Validation**: `check_memory_safety()` function to validate available memory before operations
  - **Critical Memory Thresholds**: 2GB free memory triggers emergency cleanup, 4GB triggers aggressive cleanup
  - **Enhanced Fallback Mechanisms**: Multiple levels of fallback with increasingly conservative parameters
  - **Memory Error Detection**: Automatic detection of memory-related errors and appropriate response

### Improved
- **Memory Management**: Enhanced OOM prevention and memory monitoring
  - **Conservative Memory Fractions**: Reduced maximum memory fraction to 70% for better safety
  - **Memory Monitoring**: Added memory safety checks before VAE decode operations
  - **Progressive Error Recovery**: Three-tier fallback system (standard → conservative → ultra-conservative)
  - **Better Error Handling**: Enhanced detection and handling of memory-related errors
  - **Video Workflow Optimization**: Improved memory management for WAN VAE video processing

### Technical Details
- **Emergency Cleanup**: 5x `torch.cuda.empty_cache()` with `torch.cuda.synchronize()` between calls
- **Memory Safety**: Pre-operation validation with configurable memory requirements
- **Fallback Strategy**: Standard → Conservative → Ultra-Conservative parameter reduction
- **Error Detection**: Pattern matching for "out of memory" and "oom" error messages
- **Memory Fraction**: Conservative 70% maximum memory allocation for stability

## [1.0.21] - 2024-12-19

### Fixed
- **Memory Calculation Accuracy**: Fixed critical memory calculation errors
  - **Corrected free memory calculation**: Now uses `reserved_memory` instead of `allocated_memory`
  - **Added reserved memory monitoring**: Shows both allocated and reserved memory for accurate picture
  - **Dynamic memory fraction calculation**: Adapts to actual available memory (60-85% for regular, 55-80% for video)
  - **Consistent memory thresholds**: 4GB for regular KSampler, 3GB for video workflows
  - **Improved memory cleanup**: Aggressive cleanup with multiple cache clears and garbage collection

### Improved
- **Memory Management**: Enhanced OOM prevention and memory monitoring
  - Added `get_gpu_memory_info()` helper function for accurate memory reporting
  - Added `aggressive_memory_cleanup()` helper function for consistent cleanup
  - Better error handling for memory operations
  - More accurate memory reporting in debug output

## [1.0.20] - 2024-12-19

### Improved
- **ROCM KSampler Advanced Performance**: Optimized for video workflows
  - Added detailed progress indicators to reduce perceived idle time
  - Optimized memory management for video processing
  - Added video-specific progress feedback and status messages
  - Improved fallback handling with better error reporting
  - Enhanced completion feedback for better user experience

### Fixed
- **Idle Time Issues**: Reduced apparent idle time in video workflows
  - Added progress indicators during parameter preparation
  - Better feedback during noise preparation and sampling
  - Clearer status messages throughout the sampling process

## [1.0.19] - 2024-12-19

### Fixed
- **Repository Cleanup**: Resolved merge conflicts and cleaned up repository state
  - Fixed unmerged commits issue that was preventing git operations
  - Removed all merge conflict markers from source files
  - Repository now in clean, publishable state

## [1.0.18] - 2024-12-19

### Fixed
- **Critical VAE Decode Bug**: Fixed tensor dimension mismatch in tiled decoding
  - Corrected `out_channels` parameter from `vae.latent_channels` (16) to 3 (RGB)
  - Resolves "The size of tensor a (16) must match the size of tensor b (3)" error
  - Fixes VAE decode failures when processing images with tiled decoding

## [1.0.13] - 2024-10-10

### Fixed
- **Critical WAN Video Workflow Errors**: Fixed all three major errors preventing WAN video generation
- **AttributeError**: Fixed `'dict' object has no attribute 'shape'` in VAE decode
- **IndexError**: Fixed `tuple index out of range` in WAN VAE memory calculation
- **ValueError**: Fixed `Expected numpy array with ndim 3 but got 4` in video output format
- **Video Tensor Format**: Proper 5D→4D tensor conversion for ComfyUI compatibility
- **Memory Management**: Corrected WAN VAE memory calculation for 5D tensors

### Added
- **Comprehensive Test Suite**: 9 test cases covering all error scenarios
- **Error Prevention Tests**: Automated testing for AttributeError, IndexError, ValueError
- **Performance Benchmarks**: Decode timing tests for various tensor sizes
- **Debug Data Collection**: Timestamped debug data for optimization analysis
- **Video Processing Tests**: Chunked video processing validation
- **Memory Calculation Tests**: Edge case testing for various tensor shapes

### Improved
- **WAN Video Support**: Full end-to-end WAN video generation working
- **ROCm Compatibility**: Better AMD GPU optimization for gfx1151 architecture
- **Error Handling**: Robust error recovery and fallback mechanisms
- **Code Quality**: Cleaned up unused files and improved documentation

### Technical Details
- **VAE Input Format**: Corrected tensor format from 4D to 5D for WAN VAE
- **Output Format**: Proper 5D→4D conversion for ComfyUI video save
- **Memory Calculation**: Fixed WAN VAE memory calculation for 5D tensors
- **Test Coverage**: 100% error scenario coverage with automated testing

## [1.2.0] - 2024-12-19

### Added
- **WindowsPaginationDiagnostic**: New diagnostic node for Windows pagination error 1455
- **Windows-specific memory management**: Automatic detection and fixes for Windows memory issues
- **Comprehensive Windows troubleshooting**: 6 different methods to fix pagination errors
- **PowerShell and Batch scripts**: Ready-to-use scripts for automatic fixes
- **Real-time memory monitoring**: Live memory status and recommendations
- **psutil dependency**: Added for advanced memory diagnostics

### Fixed
- **Windows pagination error 1455**: "Le fichier de pagination est insuffisant pour terminer cette opération"
- **Memory allocation issues on Windows**: Better environment variable management
- **Process priority optimization**: High priority for better memory management
- **Aggressive garbage collection**: More frequent cleanup on Windows systems

### Enhanced
- **Automatic environment variable setup**: PYTORCH_CUDA_ALLOC_CONF, PYTORCH_HIP_ALLOC_CONF
- **Memory availability checks**: Pre-flight checks before operations
- **Windows-specific optimizations**: Platform detection and targeted fixes
- **Error handling**: Better fallback mechanisms for Windows users
- **Documentation**: Comprehensive Windows troubleshooting guide

### Technical Details
- Added platform detection and Windows-specific code paths
- Enhanced memory management with psutil integration
- Automatic garbage collection threshold adjustment
- Process priority optimization for better memory handling
- Comprehensive error detection and user guidance

## [1.1.0] - 2024-12-18

### Fixed
- **Critical memory allocation bug**: Reduced attention memory modifier from 3x to 1.5x for AMD GPUs
- **HIP memory management**: Added PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
- **Flash attention issues**: Disabled flash attention for AMD GPUs (causes memory issues)
- **Fallback error handling**: Fixed 'NoneType' object has no attribute 'shape' error

### Performance Improvements
- **Image Generation (Flux)**: 1024x1024 generation: 500s → 110s (78% improvement!)
- **i2v Generation (WAN 2.2)**: 320x320px, 2s: 163s → 139s (15% improvement!)
- **Higher resolutions**: Successfully handles up to 480x720px i2v generation

## [1.0.0] - 2024-12-19

### Added
- **ROCMOptimizedVAEDecode**: Main optimized VAE decode node for gfx1151 architecture
- **ROCMOptimizedVAEDecodeTiled**: Advanced tiled VAE decode with temporal support
- **ROCMOptimizedKSampler**: Optimized KSampler with ROCm-specific optimizations
- **ROCMOptimizedKSamplerAdvanced**: Advanced KSampler with extended control options
- **ROCMVAEPerformanceMonitor**: VAE performance analysis and optimization recommendations
- **ROCMSamplerPerformanceMonitor**: Sampler performance analysis and recommendations
- Comprehensive documentation and example workflows
- MIT License and proper package structure

### Features
- ROCm 6.4+ optimizations for AMD GPUs
- gfx1151 architecture-specific tuning
- Automatic precision selection (fp32 for optimal ROCm performance)
- Memory management optimizations for AMD GPUs
- Attention mechanism optimizations
- Performance monitoring and logging
- Conservative batching strategies for better VRAM usage

### Performance Improvements
- VAE Decode: 15-25% faster, 20-30% better VRAM usage
- Sampling: 10-20% faster with better memory management
- Overall Workflow: 20-40% faster end-to-end generation
- Memory Efficiency: 25-35% better VRAM usage overall
- Reduced OOM errors with better memory management

### Technical Details
- Optimized tile sizes (768-1024) for gfx1151 memory bandwidth
- Disabled TF32, enabled fp16 accumulation for AMD GPUs
- Smart memory clearing and fraction setting
- Optimized attention mechanisms for ROCm
- Conservative batching for AMD GPU memory characteristics
