# Tela Studio v0.4.14

> **ROCm fork** — See [AMD setup and supported workflows](docs/ROCm.md) for native Rust/HIP text-to-video, resident H3 Image generation and editing. The original CUDA instructions below describe the upstream release.

[![Language: English | 简体中文 | 繁體中文](https://img.shields.io/badge/Language-EN%20%7C%20%E7%AE%80%E4%BD%93%20%7C%20%E7%B9%81%E9%AB%94-blue)](#language-support--多语言支持)
[![Release: v0.4.14](https://img.shields.io/badge/Release-v0.4.14-2563EB)](https://github.com/panxxpan/Tela-H3-Studio/releases)
[![Engine: tela v0.5.20 / main](https://img.shields.io/badge/Best%20Engine-tela%20v0.5.20%20%2F%20main-10B981)](https://github.com/sfumato-ai/tela/releases)

**English** | [简体中文](./README.zh-CN.md) | [Changelog](./CHANGELOG.md)

Tela Studio is an unofficial local web workbench for [sfumato-ai/tela](https://github.com/sfumato-ai/tela). `tela` is a native C++/CUDA CLI engine for running MiniMax-H3 (Ref2VA, FL2VA, H3-Image, FastH3 Omni, AnyFlow 2.0) and Viggle Remake models locally. Tela Studio wraps it in a clean desktop UI with dedicated **Beginner Mode** and **Pro Mode** workspaces, **Light / Dark Theme** switching, **English / Simplified Chinese / Traditional Chinese**, and **Multi-GPU** selection.

![Tela Studio v0.4.3 Main Interface](./docs/screenshots/tela-studio-main.png)

> This repository contains only the interface layer (`studio/`, `启动Tela创作中台.bat`, localization assets, and tools). The `tela` engine, CUDA runtime libraries, and model weights are not bundled. This project is independent and not affiliated with Sfumato AI.

---

## Language Support / 多语言支持

**English, 简体中文, and 繁體中文** are built into both **Beginner** and **Pro** workspaces across **Character Swap, Video Generation, and High-Resolution Images**.

- Click **简体**, **繁體**, or **EN** in the top bar to switch instantly without restarting.
- Your preference is stored in the browser (`tela.ui.language`) and restored automatically on future visits.
- Switching languages affects presentation only — model identifiers, user prompts, CLI flags, and generation payloads stay 100% identical.
- See the [localization guide](./docs/I18N.md) for the i18n architecture, `tools/audit_i18n.py` maintenance workflow, and adding new languages.

## What's New in v0.4.14

- **Exact 5s Reference Video Duration Preservation (No More 4s Truncation)**:
  - Fixed Swap `5s Preview` slicing (`-t 5.1` producing 122–123 frames floored to `107 frames = 4.46s` on MiniMax-H3's `17k + 5` grid) by switching preview extraction to exact `124 frames` (`-frames:v 124 -t 5.18`) and changing default `start_sec` from `4.0` to `0.0` (with auto-clamping on uploaded ≤ 5.5s clips).
  - Added automatic `17k + 5` tail-frame clone padding (`tpad=stop_mode=clone` + silent `apad`) before rendering and atomic exact-frame trimming back to source length afterward across Swap and Video Inpaint (including 5.00s / 120-frame inputs and non-24fps canvases), while recording real probed `duration` / `frames` into `.meta.json`.
- **OS CSPRNG True Random Seeds Across All Modes**:
  - Removed hardcoded Swap default seed `1489` across Beginner/Pro Swap UI, `SwapGenReq`, and MCP `run_swap` (now `-1` random by default).
  - Resolved negative (`-1`) seeds using OS CSPRNG (`secrets`) at batch enqueue and in every worker (Video, Image, Swap, Standalone SeedVR2, and Storyboard `--shots`), logging the resolved positive seed and surfacing it in stage metadata & `.meta.json` while keeping `params.seed = -1` for parameter reuse.

### Earlier in v0.4.13

- **Upstream `sfumato-ai/tela v0.5.20` Full Adaptation**:
  - Updated `BEST_TELA_VERSION` to **`0.5.20`**, enabled Turing (`sm_75`) GPU support on `tela v0.5.20+` while enforcing Ada+ (`sm_89+`) gating for `attn=fp8`, preserved additive `tela doctor --json` capabilities, and added Windows non-ASCII temporary staging for new `v0.5.20` CLI file flags.
  - Added **RelayVSR ×4** (`relayvsr_x4` + dedicated ×4 Flash VAE), **Fun ControlNet-Union v2** (`--controlnet` + `--control`, default-OFF & collapsed in Pro workspaces), **Steering Vectors** (`--dial` with strength & `:hold`, default-collapsed in Pro workspaces), `--ref` modifiers (`:match`, `:max`, `:prompt`), `--spark-reblock-reuse`, and unblocked chained `--shots --upscaler` on `v0.5.20+`.
- **Dedicated SelfLift Latent Upscaler Layer (`H3 3D-Conv v1` / `H3 LMS v0.1`) & Strict Pipeline Ordering**:
  - Split **`H3 3D-Conv v1`** and **`H3 LMS v0.1`** into independent selectable & downloadable catalog entries (mutually exclusive pick-one weights) with live bound-file status hints and header validation (`latent_upscale_models/*.safetensors`).
  - Promoted **Latent Upscaler (`SelfLift` / `--latent-upscaler`)** into its own default-OFF layer **strictly before** Post-Render Pixel Upscaling (`05` → `06` in Pro Video, `04` → `05` in Pro Swap) plus a clean default-OFF dropdown in Beginner Video & Swap, with automatic step splitting (`S1+S2`) and 3 mode labels: `split（换模型二采）`, `refine（同模型二采）`, and `upscale_only（纯放大）`.
  - Enabled automatic **2-pass sequential chaining** (`Pass 1 + SelfLift` → release VRAM → `Pass 2 Pixel Upscaler`) when both Latent and Pixel upscalers are active simultaneously, updating CLI previews, 3-stage resolution pills (`base → stage2 → final`), and `>4K` high-resolution warnings.

### Earlier in v0.4.12

- **Community PRs Merged & Audited ([PR #31](https://github.com/panxxpan/Tela-H3-Studio/pull/31), [#32](https://github.com/panxxpan/Tela-H3-Studio/pull/32), [#33](https://github.com/panxxpan/Tela-H3-Studio/pull/33))**:
  - Separated Model Manager calibration vs. local folder scan controls and added per-mode **Model Readiness** indicators above Run/Queue buttons (thanks **[@98jinshanshan](https://github.com/98jinshanshan)**).
  - Integrated Swap **Onion Skin** overlay comparison mode with dual opacity sliders and synchronized playback controls, normalized and verified across all locales (thanks **[@wangqianreally](https://github.com/wangqianreally)**).
- **Multi-Directory Extra Model Roots ([Issue #34](https://github.com/panxxpan/Tela-H3-Studio/issues/34)) & Upload SHA-256 Deduplication ([Issue #30](https://github.com/panxxpan/Tela-H3-Studio/issues/30))**:
  - Added configurable `extra_model_dirs` read-only model root discovery across multiple drives/directories (thanks **[@jerryYuX](https://github.com/jerryYuX)**), plus automatic SHA-256 upload deduplication and safe orphan-file storage cleanup (thanks **[@chenfanjey](https://github.com/chenfanjey)**).
- **Custom Resolution (`W × H`) Across Video, Swap & Image**:
  - Added 32px-aligned custom width/height inputs with instant `⇄` flip, live MP display, L3 extreme-MP guards, MCP support, and workspace restoration.
- **UI Layout Overhaul, Docked Color-Bar Hardware HUD & Community Workflow Tools**:
  - Permanently centered top `.task-tabs` via symmetric 3-column CSS Grid, eliminated `.p-rail` horizontal scrollbars in Chinese & English, highlighted expanded Pro pipeline headers in Light/Dark themes, and added a right-docked collapsible **Hardware Monitor HUD (`#hwDock`)** with 100% color-coded load meters (`GPU` / `VRAM` / `CPU` / `RAM`).
  - Integrated log auto-collapse on completion, Swap **AI Watch-Prompt (`AI 看片写词`)**, hard-cut detection (`检测切镜`), and **Reinhard Color Transfer** for still images.
- **MiniMax H3 Prompt Guide, H3-Image-PE AI Expansion & Smart Submode Templates**:
  - Added top-bar & per-card read-only collapsible **Prompt Writing Reference Guide (`#promptGuideModal`)** with context-aware topic expansion and **Chapter 7: H3-Image Still & Inpaint Rules**, upgraded still-image AI prompt expansion to align with **MiniMax-H3-Image-PE** rules, and made all Video/Image/Swap template buttons adapt cleanly to the active submode & engine.

### Earlier in v0.4.11

- **Bundled Official MiniMax-H3 Prompt Skill ([Issue #25](https://github.com/panxxpan/Tela-H3-Studio/issues/25))**:
  - Shipped `studio/skills/h3-prompt-writing/` (`SKILL.md`, `references/base-en.txt`, `references/ref-en.txt`) and a unified backend router (`studio/h3_prompt_skill.py`) shared by `/api/ai-write-prompt` and `/api/polish-prompt`.
  - Automatically routes `T2VA` / `I2VA` / `FL2VA` / `L2VA` to `base-en.txt` and `Ref2VA` / H3 6-section swap to `ref-en.txt` (while keeping H3-Image, Viggle Edit, concise swap, and AI Vision isolated), with `max_tokens=3000`, schema/alignment/`||`-beat validation + 1 automatic corrective retry, structured metadata (`skill_id`, `h3_input_mode`, `h3_guide`, `h3_validation`), and atomic self-updater integrity checks.
- **Chinese Windows GBK (CP936) ↔ UTF-8 Hardening ([Issue #27](https://github.com/panxxpan/Tela-H3-Studio/issues/27))**:
  - Forced `chcp 65001`, `PYTHONUTF8=1`, and UTF-8 stdio across launcher scripts, supervisor, updater, and backend; added UTF-8 → GB18030 safe text decoding; staged non-ASCII CLI inputs and storyboard shot prompts to pure-ASCII UTF-8 `@file` paths (`ensure_ascii=True`) so `tela <= v0.5.18` no longer crashes with CP936 mapping errors; updated recommended best engine to **`tela v0.5.19`**.
- **21:9 Ultrawide Aspect Ratio Support ([PR #28](https://github.com/panxxpan/Tela-H3-Studio/pull/28))**:
  - Added 32-aligned `21:9` resolution tiers across Video (`0.38`–`2.0 MP`), Character Swap, and Still Image (`4mp`/`8mp`/`16mp`), auto aspect classification (`ratio >= 2.05`), MCP schemas, and trilingual UI options. Thanks to **[@pokedo0](https://github.com/pokedo0)**.
- **Unlimited Multi-LoRA Stacking ([Issue #23](https://github.com/panxxpan/Tela-H3-Studio/issues/23))**:
  - Added dynamic `+ Additional LoRA` stacking controls (model + independent strength + `auto`/`branch`/`fold`/`ref` mount mode) across Pro Video, Character Swap, and Image workspaces while keeping `lora2` backward compatibility and L3 multiple acceleration-LoRA warnings.
- **Storyboard Per-Shot Render, Chaining, Auto-Split & Lossless Concat ([Issue #13](https://github.com/panxxpan/Tela-H3-Studio/issues/13))**:
  - Added per-shot **Render / Re-roll Shot**, one-click **Chain Prev Last Frame** into the next shot's start frame, automatic individual shot MP4 splitting after storyboard generation (`shots_split_export`), and lossless/fallback **Concatenate Rendered Shots** (`POST /api/storyboard/concat`).
- **Scheduler Presets, Persistent Expert Mode, Custom Recipe Fidelity & Mode Hints ([Issue #26](https://github.com/panxxpan/Tela-H3-Studio/issues/26))**:
  - Added `linear` / `simple` / `sgm_uniform` / `karras` / `beta` scheduler presets generating strictly decreasing `--knots` schedules, persistent **Free Experiment (`expert_override_default`)** across restarts, exact checkpoint/extra-LoRA/steps/scheduler restoration in custom recipes, and 1-line video submode selection hints.
- **Live Log Auto-Scroll & Packaging Integrity Gate**:
  - Fixed live task log auto-scroll stalling/jumping with `overflow-anchor: none`, smart scroll-up pause + floating **Jump to bottom** button, `requestAnimationFrame` reveal/reparent sync, and a 2,000-line DOM cap; wired `studio.updater.validate_update_archive()` into `tools/build_release.py` (`--verify <zip>`) to guard against `studio_config.json` leaks and incomplete skill bundles.

### Earlier in v0.4.9

- **Video Custom Duration Fix (`durCustomMode`)**: Fixed custom seconds input snapping back to presets or hiding mid-edit in both Beginner and Pro modes.
- **Studio ↔ `tela` Engine Alignment & Audit Fixes**: Fixed Inpaint `--frames` canvas alignment, ComfyUI fallback discovery (`TELA_MODELS` / `--models`), `--video-vae-decode` flag ordering, global `text_quant` / `text_int4` encoder precedence, standalone Upscale history/last-frame/MCP artifact handoffs & SeedVR2 `0`-value modifiers, storyboard per-shot fidelity / scalar `--shift` / `refmod` reset, `--pins` `17k+5` bounds, `--cuda-graph auto`, `refmod`/`quantize` worker budgets, CodecOPSD & `pcrg` validation, full-key BF16 encoder detection, and GPU switch rollback.

### Earlier in v0.4.8

- **Pipeline-Integrated Chained Upscaling (Option A, while preserving the standalone AI Upscale tab)**:
  - Promoted `--upscaler` controls out of collapsed subsections into dedicated Pro pipeline steps (**`05 AI Upscale`** for Video, **`04 AI Upscale`** for Swap and Image) with one-click toggle switches, live output resolution preview pills (e.g., `RelayVSR 2× → 2624x1472`), and engine-specific fine-tuning (**RelayVSR** `detail` + `interval`; **SeedVR2** `color-fix` + `tile`).
  - Added live upscaled output dimension badges in Beginner mode synced across all workflows.
  - Added an L3 guard (`shots_chained_upscaler_compound`) preventing upstream multi-shot storyboards (`--shots`) from compounding resolution repeatedly (`2×→4×→8×`) when `--upscaler` is enabled, and updated `.meta.json` / gallery metadata to record actual upscaled `size` alongside `base_size`.

### Earlier in v0.4.7

- **Native RelayVSR & SeedVR2 Upscaling (Upstream `tela main` Adaptation)**:
  - Adapted for upstream [sfumato-ai/tela](https://github.com/sfumato-ai/tela) `main` (`tela 0.5.18`, ABI v5) native `--upscaler` support for **RelayVSR** (2D image & temporal video super-resolution, 2×) and **SeedVR2** (3B/7B diffusion upscaler).
  - Added a dedicated **AI Upscale (`高清超分`)** workspace tab supporting standalone `-i <path> --upscaler ...` enhancement for images and videos, plus one-click `"2× Upscale"` actions on stage previews and history cards.
  - Added optional post-render **chained `--upscaler`** controls inside Video, Swap, and Image workflows, plus **Model Manager** download bundles and filename/folder collision-safe resolution (`relayvsr_x2_int8_convrot.safetensors`, SeedVR2 3B/7B & VAEs).
- **Upstream `res_2s`, `--ram-budget` & `--spill-dir`**:
  - Added the `res_2s` sampler option (with L0 `tela_caps` capability gating), plus Settings controls for `--ram-budget` (`--ram-budget`) and `--spill-dir` host memory/SSD spill management.
- **Custom VRAM Limit Fixes & Full-Aspect Reference Previews**:
  - Fixed Settings custom VRAM budget bounds validation (`NaN`/`Infinity`/out-of-range), preserved unsaved edits across Multi-GPU device switching, fixed `low_vram` policy ordering, fixed 16 GB `"high"` mode silently clamping to `12gb`, and eliminated false `commit_tight` warnings on 32 GB hosts when 4-bit text encoders are installed.
  - Changed reference upload thumbnails, storyboard mini drops, and queue thumbnails to `object-fit: contain` so vertical/landscape images display in full without cropping.
- **Comprehensive Stability, CUDA 13 & WebUI Fixes**:
  - Fixed CUDA 13 (`nvidia/cu13/bin/x86_64`) DLL detection & CUDA 12/13 masking, non-destructive `PATH` refresh, `COMFYUI_MODELS` forwarding, CP936-safe Chinese folder picker / `doctor --json`, `bootstrap.ps1` zero-Python stdout leak, `bind()` port availability checks, secret masking & atomic config writes, rollback backup preservation, Storyboard/Inpaint/Swap/RefMod/ComfyUI importer bugs, and WebUI queue/submode payload isolation.

### Earlier in v0.4.6

- **Multi-Item Queue Output Saving & Gallery Refresh Fix**:
  - Fixed queued batch completions getting skipped during `<1ms` task transitions via monotonic `completion_seq` tracking + deduplicated SSE `queue_event: "done"` broadcasts, refreshing the right-side Gallery (`<= 24` cards), Stage, and History on every intermediate completion and trailing failure.
  - Added ASCII-safe temporary staging (`_prepare_render_out_path` / `_finalize_render_out_path`) for `tela.exe` outputs, `@shots`, and unique per-task Swap guide files so Chinese / non-ASCII output names or workspace paths save reliably to `outputs/`, extended `_1`/`_2` collision auto-incrementing to empty `out_name` fallbacks, deep-copied queued payloads, and reused cached GPU probes while busy.
- **Full `tela v0.5.18` Compatibility (`v0.5.9–v0.5.18`)**:
  - Unlocked **NVFP4-AWQ Qwen3-VL** (`text=nvfp4`) on **RTX 30 / 40 series (`sm_86` / `sm_89`)** via bf16-dequant on `tela >= 0.5.11` (`nvfp4a8` remains RTX 50 Blackwell).
  - Unlocked combining `--first-frame` / `--last-frame` with `--ref` inside Storyboard shots on `tela >= 0.5.13`.
- **Multi-Reference Mouse Drag-to-Reorder ([Issue #22](https://github.com/panxxpan/Tela-H3-Studio/issues/22))**: Added drag-and-drop reordering (`⋮⋮` handle + `↑`/`↓` buttons) across Image Gen refs, Video Multi-Ref items, Swap extra refs, and RefMod compiler draft refs with live `<Picture N>` index updates. Thanks to **[@vstone2024](https://github.com/vstone2024)**.
- **Storyboard Pika Follow-Shot-1 Lock & RefMod Disk Deletion**:
  - Fixed Storyboard Mode 2 (`RefMod`) routing (`ref2va`) and cross-role Pika/AnyFlow LoRA preservation + added **"Follow Shot 1 sampling settings"** (`shots_follow_first=True`) so Shot 2+ keep Pika 6-step speed instead of falling back to 25-step native denoising.
  - Added `DELETE /api/refmods/{name}` & UI RefMod deletion buttons and fixed string-format shot RefMod editing/removal.
- **Community Issues Resolved**:
  - **[#19](https://github.com/panxxpan/Tela-H3-Studio/issues/19)** (**[@yishiqwq](https://github.com/yishiqwq)**): Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` across startup, `doctor --json`, and `render` subprocesses so `--device` always matches `nvidia-smi`.
  - **[#18](https://github.com/panxxpan/Tela-H3-Studio/issues/18)** (**[@yishiqwq](https://github.com/yishiqwq)**) & **[#21](https://github.com/panxxpan/Tela-H3-Studio/issues/21)** (**[@madisonTc](https://github.com/madisonTc)**): Added Tsinghua -> official PyPI fallback for download SDK setup and direct `https://huggingface.co` fallback after `hf-mirror.com` with clearer proxy/SSL hints.
  - **[#16](https://github.com/panxxpan/Tela-H3-Studio/issues/16)** (**[@eokoo](https://github.com/eokoo)**): Replaced automatic ComfyUI folder hardlinks with read-only recursive subfolder discovery and direct nested CLI paths.
  - **[#20](https://github.com/panxxpan/Tela-H3-Studio/issues/20)** (**[@yishiqwq](https://github.com/yishiqwq)**): Added stdlib image dimension + EXIF rotation probing (`api/upload`, `api/gallery`), auto aspect-ratio selection on reference image upload, and aspect-aware portrait thumbnails.
  - **[#14](https://github.com/panxxpan/Tela-H3-Studio/issues/14)** (**[@dj1394](https://github.com/dj1394)**): Sorted current-bundle required models to the top of the Model Manager catalog with `"Required"` badges and auto-expanded missing files.

> Full release history: see **[CHANGELOG.md](./CHANGELOG.md)** ([中文更新日志](./CHANGELOG.zh-CN.md)).

## Requirements

- **OS & GPU**: Windows 10 or 11 with an NVIDIA GPU (6 GB VRAM minimum). Prebuilt `tela` binaries target `sm_86`, `sm_89`, and `sm_120` (RTX 30, 40, and 50 series). Multi-GPU systems (e.g., RTX 40 + RTX 50) are supported via the built-in `--device` selector.
- **Driver**: NVIDIA driver supporting CUDA 12.8+ (`572+` recommended on Windows).
- **Disk Space**: 40 GB+ free space for models (4-bit Qwen3-VL & Viggle INT4 cut footprint roughly in half; existing ComfyUI models can be reused read-only via zero-space discovery in **Settings** / **Models**).
- **System Memory**: On machines with 32 GB RAM or less, set a 45–65 GB Windows page file on SSD. Tela Studio reads real available commit memory and VRAM for live OOM protection.
- **Python**: Python 3.9+ (portable Python 3.12 is downloaded automatically on first launch if missing).
- **Tela Engine**: Download `tela-windows-x86_64-cu134.zip` (CUDA 13+ drivers) or `tela-windows-x86_64-cu128.zip` from [tela Releases](https://github.com/sfumato-ai/tela/releases) (or build upstream `main` for native **RelayVSR** / **SeedVR2** upscaling) and extract it. Best compatible with **tela v0.5.20 / main** (backward compatible with `v0.5.1+` via automatic L0 version gating).

## Installation

1. Download `Tela-H3-Studio-v0.4.14.zip` from [Releases](https://github.com/panxxpan/Tela-H3-Studio/releases) (or click **Code → Download ZIP**) and extract it.
2. Copy `studio/`, `run_tela.py`, and `启动Tela创作中台.bat` into your extracted `tela` folder alongside `bin`:

   ```text
   D:\Tela\
   ├── bin\tela.exe           from the official tela release
   ├── assets\                from the official tela release
   ├── presets\               from the official tela release
   ├── studio\                from this repository
   ├── run_tela.py            from this repository
   └── 启动Tela创作中台.bat    from this repository
   ```

3. Double-click `启动Tela创作中台.bat`. Keep the background console window open while using the workbench.
4. Click **Models** (模型管家) in the top bar:
   - **Multi-GPU users**: Pick your preferred GPU from **Active GPU Device (`--device`)** first so precision recommendations (e.g., `NVFP4` on RTX 50 series vs. `INT4` on RTX 30/40 series) match that card.
   - **Existing ComfyUI users**: Point to your ComfyUI models folder and click **Link / Scan** to reuse MiniMax-H3 weights with zero extra disk usage.
   - **Fresh setup**: Pick a model directory, select the features you want, and click **Download Bundle** to automatically set up CUDA 12 runtime libraries, FFmpeg, and model weights.

## Key Features

- **Dual Workspaces & L0–L6 Pipeline Guard**: Seamless sync between **Beginner Mode** and **Pro Mode** (`01 Pipeline & Models → 02 Media & Audio → 03 Canvas & Windowing → 04 Sampling & Checks`), uniform 6-card pipeline presets (LightX2V 8-step, Pika Flex 6-step, CZX 15-step, Native 25-step + TeaCache, pi-H3 4-step DWD, Auto Reset), live conflict diagnostics with one-click fixes, and a mandatory Pre-Flight Check before every render.
- **Multi-GPU Selection & `CUDA_VISIBLE_DEVICES` Support**: Switch GPUs on the fly from **Models** or **Settings**. Automatically passes `--device N` to `tela doctor`, `render`, and `quantize`, and aligns hardware checks, precision recommendations, and VRAM budgets to the selected GPU.
- **Single-Pass Default & Adaptive 6 GB–32 GB+ Block Streaming**: Video generation renders in one continuous pass by default (only splitting into windows when explicit `||` beats are written, avoiding unwanted scene repetition). Adaptive `--vram-budget` 50-layer block streaming protects 6 GB–32 GB+ GPUs (with `--preload-codecs off` on ≤12 GB cards), plus manual **Conservative / Recommended / Aggressive / Custom GB** VRAM safety lines in **Settings**.
- **Character Swap & Viggle Remake Editing**: Supports both **Ref2VA Classic Swap** and **Viggle Remake 6-step Swap / Video Edit** (`--remake on`, `--pins`, `--keyframe-until`, `0.38/0.57 MP` ladder, `0.28 MP` guide speedup), frame-locked side-by-side and draggable curtain comparison, aspect-preserving center crop, 5-second preview or unlimited full-length output, and anti-bleed controls.
- **Video Generation**: Standard T2V/I2V, Multi-Reference (`≤9 images + 1 video + 1 audio`), and First/Last Frame (FL2VA). Official `0.4 / 0.5 / 0.7 / 0.98 / 1.5 / 2.0 MP` resolution ladder, fractional durations (e.g. `2.5s`) snapping to `17k+5` frames, prompt-driven `||` Context Window beat sizing, and `v0.4.21` `--ref-cache`, `attn=fp4`, feathered `vae-video-dec=int8|int8:bf16`, `--crf`, `--pix-fmt`, and `--cuda-graph` controls.
- **Sampling Recipes, ComfyUI Importer & Official H3 AI Prompting**: Interactive SVG `--knots` Sigmas editor, ComfyUI JSON parameter extractor (ignoring bypassed `strength=0` nodes), and optional OpenAI-compatible AI prompt assistant following official MiniMax-H3 formatting (`[Shot 1]`, verbatim `<d>` dialogue, `N/A` default music).
- **16 MP Still Images & AI High-Res Upscaling**: Uses native **H3-Image** by default (6-step PDD with `--audio none` and Ostris 2D Image VAE), gracefully falling back to single-frame video checkpoints only if H3-Image is absent; supports `4 MP / 8 MP / 16 MP` grids, `4:3` framing, and one-click handoff to Swap, Video, or **AI Upscale** (**RelayVSR** & **SeedVR2** 3B/7B via `--upscaler`, standalone or chained).
- **Host RAM Budget & NVMe Spill**: Configure `--ram-budget` and `--spill-dir` right inside **Settings** alongside per-GPU VRAM safety presets, multi-GPU selection, and one-click CUDA 12/13 runtime repair.

Generated outputs are saved under `outputs/` alongside `.meta.json` parameter snapshots for one-click gallery playback and parameter reuse.

## Acknowledgments

Thank you to the community members and upstream authors who helped shape Tela Studio:

- **[@98jinshanshan](https://github.com/98jinshanshan)** — Contributed Model Manager calibration/scan separation and per-mode Model Readiness status strips integrated in `v0.4.12` ([PR #31](https://github.com/panxxpan/Tela-H3-Studio/pull/31), [PR #32](https://github.com/panxxpan/Tela-H3-Studio/pull/32)).
- **[@wangqianreally](https://github.com/wangqianreally)** — Contributed the Swap Onion Skin overlay comparison mode and trilingual translations integrated in `v0.4.12` ([PR #33](https://github.com/panxxpan/Tela-H3-Studio/pull/33)).
- **[@jerryYuX](https://github.com/jerryYuX)** — Proposed configurable multi-directory extra model roots (`extra_model_dirs`) landed in `v0.4.12` ([Issue #34](https://github.com/panxxpan/Tela-H3-Studio/issues/34)).
- **[@chenfanjey](https://github.com/chenfanjey)** — Reported duplicate upload/output storage growth, leading to SHA-256 upload deduplication & cleanup landed in `v0.4.12` ([Issue #30](https://github.com/panxxpan/Tela-H3-Studio/issues/30)).
- **WeChat Community Workbench Contributor** — Shared community workbench enhancements & UX ideas adapted in `v0.4.12` (real-time hardware monitor HUD, log auto-collapse, Swap Watch-Prompt, hard-cut detection, H3 prompt reference guide, Reinhard color transfer).
- **[@pokedo0](https://github.com/pokedo0)** — Contributed `21:9` ultrawide aspect ratio support landed in `v0.4.11` ([PR #28](https://github.com/panxxpan/Tela-H3-Studio/pull/28)).
- **[@jovanyGao](https://github.com/jovanyGao)** — Reported Windows GBK/UTF-8 prompt encoding errors resolved in `v0.4.11` ([Issue #27](https://github.com/panxxpan/Tela-H3-Studio/issues/27)).
- **[@MarsSovereign](https://github.com/MarsSovereign)** — Contributed UX feedback driving scheduler presets, persistent expert mode, custom recipe fidelity, and mode hints in `v0.4.11` ([Issue #26](https://github.com/panxxpan/Tela-H3-Studio/issues/26)).
- **[@Ning-987](https://github.com/Ning-987)** — Requested unlimited single-task multi-LoRA stacking landed in `v0.4.11` ([Issue #23](https://github.com/panxxpan/Tela-H3-Studio/issues/23)).
- **[@yishiqwq](https://github.com/yishiqwq)** — Contributed detailed diagnostics, root-cause writeups, and test criteria for multi-GPU `CUDA_DEVICE_ORDER=PCI_BUS_ID` ordering, pip official PyPI fallback on HTTP 403, and vertical aspect auto-detection & gallery layout fixed in `v0.4.5` ([Issues #18](https://github.com/panxxpan/Tela-H3-Studio/issues/18), [#19](https://github.com/panxxpan/Tela-H3-Studio/issues/19), [#20](https://github.com/panxxpan/Tela-H3-Studio/issues/20)), and proposed integrating the official MiniMax-H3 prompt-writing skill in `v0.4.11` ([Issue #25](https://github.com/panxxpan/Tela-H3-Studio/issues/25)).
- **[@vstone2024](https://github.com/vstone2024)** — Proposed drag-and-drop reference image reordering to keep `<Picture N>` indices intact ([Issue #22](https://github.com/panxxpan/Tela-H3-Studio/issues/22)).
- **[@madisonTc](https://github.com/madisonTc)** — Reported `hf-mirror.com` download failures and logs, leading to direct HuggingFace fallback and clearer SSL/proxy guidance ([Issue #21](https://github.com/panxxpan/Tela-H3-Studio/issues/21)).
- **[@dj1394](https://github.com/dj1394)** — Requested highlighting and auto-expanding required bundle models in Model Manager for local weight reuse ([Issue #14](https://github.com/panxxpan/Tela-H3-Studio/issues/14)).
- **[@eokoo](https://github.com/eokoo)** — Reported the global drag-and-drop browser navigation bug fixed in `v0.4.1` ([Issue #12](https://github.com/panxxpan/Tela-H3-Studio/issues/12)) and the ComfyUI `loras/` root hardlink duplication bug fixed in `v0.4.5` ([Issue #16](https://github.com/panxxpan/Tela-H3-Studio/issues/16)).
- **[@BIGWOO](https://github.com/BIGWOO)** — Contributed Traditional Chinese (`繁體中文`) localization support ([PR #11](https://github.com/panxxpan/Tela-H3-Studio/pull/11)).
- **爱鼓捣的大白（微信一群）** — Contributed real-world stability and UX improvements adopted in `v0.3.5` and `v0.3.7`: `run_tela.py` ComfyUI `python_embeded` (`._pth`) fix, SSE log auto-reconnect & smart scrolling, elapsed timer, `is_accel_lora` & `runtime_mixed` guards, empty-description swap prompt hardening, horizontal Pro pipeline rail, `@` reference autocomplete, Lightbox preview, and per-tab gallery filtering.
- **[@xiyunyun](https://github.com/xiyunyun)** — Fixed Windows `ffprobe` / `tela` path issues with non-ASCII / Chinese uploaded filenames ([PR #3](https://github.com/panxxpan/Tela-H3-Studio/pull/3)).
- **[@aigc-unclejoel](https://github.com/aigc-unclejoel)** — Contributed the full Simplified Chinese / English bilingual UI, automated localization tests, and `tools/audit_i18n.py` ([PR #2](https://github.com/panxxpan/Tela-H3-Studio/pull/2)).
- **[@jammyjaccy](https://github.com/jammyjaccy)** — Proposed and detailed the multi-GPU device selection (`--device`) and `CUDA_VISIBLE_DEVICES` workflow ([Issue #1](https://github.com/panxxpan/Tela-H3-Studio/issues/1)).
- **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)** — Built the upstream native C++/CUDA inference engine powering MiniMax-H3 and Viggle Remake.

## License

[Source-Available Community License v1.0](./LICENSE). Free for personal, non-commercial use. Organizations at or above USD 1 million in annual revenue or cumulative funding require a commercial license. Redistributions must retain the license and document modifications.
