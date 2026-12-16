# -*- coding: utf-8 -*-
"""ROCm-specific video, image, and swap compilers plus readiness helpers.

This module contains the AMD ROCm command/status logic extracted from the legacy
monolithic studio/app.py.  It keeps the upstream module DAG intact: it must not
import studio.app or studio.compilers.pipelines.
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import re
from typing import Any

from studio.catalog.definitions import MODEL_CATALOG
from studio.catalog.scanner import (
    resolve_model_cli_spec,
    scan_models_directory as _scan_models_directory,
)
from studio.compilers.media_grid import (
    CZX_15STEP_KNOTS,
    PIKA_6STEP_KNOTS,
    VIDEO_SIZE_MAP,
    _IMAGE_EXTS,
    _VIDEO_EXTS,
    _calc_h3_tail_pad_frames,
    _format_ref_spec_with_modifiers,
    _is_video_path,
    _parse_custom_size,
    _parse_ref_item_modifiers,
    parse_and_validate_pins,
    parse_extra_cli_args,
    probe_media_file as _probe_media_file,
    resolve_video_size,
)
from studio.compilers.solver_guards import (
    _add_conflict,
    _format_cmd_display,
    _format_vram_budget_gb,
    compute_vram_budget_presets,
)
from studio.compilers.specs_features import (
    _format_lora_spec,
    _resolve_guide_mp,
)
from studio.core.config_store import _fallback_model_roots, _normalize_text_quant
from studio.core.context import DEFAULT_CONTEXT, app_attr
from studio.core.hardware_doctor import (
    _device_cli_flags,
    _rocm_image_formats,
    compute_ram_budget_flags,
    find_tool as _find_tool,
)

_COMPLETE_PROMPT_RE = re.compile(
    r"<Video\s+\d+>|<Audio\s+\d+>|^\s*(subject_definitions:|integrated_multimodal_description:|For the target video|How the reference pictures align|#\s*H3|##\s*【)",
    re.IGNORECASE | re.MULTILINE,
)
_SWAP_WRAP_HEAD = "replace the "
_SWAP_WRAP_MID = " in <video 1> with a single character ("


def _is_complete_prompt(text: str) -> bool:
    return bool(_COMPLETE_PROMPT_RE.search(text or ""))


def _unwrap_nested_swap_prompt(prompt: str) -> str:
    text = (prompt or "").strip()
    low = text.lower()
    if not low.startswith(_SWAP_WRAP_HEAD):
        return text
    mid = low.find(_SWAP_WRAP_MID)
    if mid == -1:
        return text
    open_idx = mid + len(_SWAP_WRAP_MID) - 1
    depth = 0
    close_idx = -1
    for i in range(open_idx, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                close_idx = i
                break
    if close_idx == -1 or not text[close_idx + 1 :].lstrip().lower().startswith("from <picture 1>"):
        return text
    inner = text[open_idx + 1 : close_idx].strip()
    return inner if _is_complete_prompt(inner) else text


def _tela_exe() -> Path:
    return app_attr("TELA_EXE", DEFAULT_CONTEXT.TELA_EXE)


def _rocm_video_dits(scan: dict[str, Any]) -> list[dict[str, Any]]:
    return [d for role in ('fl2va', 'ref2va') for d in scan.get('available_dit', [])
            if d.get('role') == role and d.get('precision') == 'int4' and d.get('rocm_video_int4')]


def _rocm_video_frames(seconds: float) -> int:
    if not math.isfinite(seconds) or not 0.5 <= seconds <= 600:
        raise ValueError('视频时长需为 0.5–600 秒')
    return math.floor(seconds * 24 + 0.5)


def _rocm_video_inputs(req: 'VideoGenReq', caps: dict[str, Any], preview: bool, require) -> tuple[str, list[str], str]:
    """Resolve standard I2V, temporal anchors and ordered reference sheets separately."""
    mode = req.video_submode
    single, first, last = (v.strip() for v in (req.ref_image, req.first_frame, req.last_frame))
    require(mode in ('standard', 'fl2va', 'multiref') and not any((req.canvas_path, req.mask_path,
            req.facefix, req.shots, req.refmods, req.audio_file, req.control_media)),
            'rocm_video_input', '当前 ROCm 视频支持文字、首尾帧或多张参考图片。请移除其他输入。')
    flags = []
    def image(path):
        return (bool(path) and not path.startswith('--') and Path(path).suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp')
                and (preview or Path(path).is_file()))
    if mode == 'multiref':
        require(caps.get('reference_to_video') is True, 'rocm_reference_video', '请更新支持 Ref2VA 图片参考的 ROCm 引擎。')
        limit = caps.get('video_max_reference_images')
        limit = min(limit, 9) if type(limit) is int and limit > 0 else 9
        guides = sum(_is_video_path(v) for v in req.ref_items)
        files_supported = caps.get('video_reference_files') is True
        require(not (first or last or single) and bool(req.ref_items) and len(req.ref_items) - guides <= limit
                and guides <= int(files_supported), 'rocm_video_ref_count',
                f'Ref2VA 最多接受 {limit} 张参考图' + ('和 1 段视觉参考视频。' if files_supported else '，当前引擎不支持参考视频。'))
        for spec in req.ref_items:
            item = _parse_ref_item_modifiers(spec)
            path = item['path']
            video = _is_video_path(path)
            size = item['size_spec'] or ('0.23mp' if video else 'match')
            valid_size = (size == 'match' or (size.endswith('mp') and _positive_video_area(size[:-2])) or
                          bool(re.fullmatch(r'[1-9]\d{0,3}x[1-9]\d{0,3}', size)))
            if video:
                valid = files_supported and not path.startswith('--') and (preview or Path(path).is_file())
            else:
                valid = image(path)
            require(valid and not any((item['win_spec'], item['size_conflict'], item['prompt_only'])) and valid_size,
                    'rocm_video_ref_format', '参考素材或尺寸无效。暂不支持音频文件、分窗或纯语义参考。')
            flags += ['--ref', _format_ref_spec_with_modifiers(path, size_spec=size)]
        return 'ref2va', flags, 'Ref2VA'
    if mode == 'fl2va':
        require(caps.get('video_keyframes') is True, 'rocm_video_keyframes', '请更新支持 FL2VA 首尾帧的 ROCm 引擎。')
        require(bool(first or last) and not (single or req.ref_items), 'rocm_video_frame_input',
                '请至少选择一张首帧或尾帧图，不要混用多参考图。')
    else:
        require(not (first or last or req.ref_items), 'rocm_video_mixed_inputs', '请切换到首尾帧或多参合拍模式。')
        if not single:
            return '', [], 'T2V'
        require(caps.get('image_to_video') is True, 'rocm_image_to_video', '请更新支持图生视频的 ROCm 引擎。')
        first = single
    for flag, path in [('--first-frame', first), ('--last-frame', last)]:
        if path:
            require(image(path), 'rocm_video_keyframe_file', '首尾帧需要有效的 PNG、JPEG 或 WebP 图片。')
            flags += [flag, path]
    return 'fl2va', flags, 'FL2VA' if first and last else ('I2VA' if first else 'L2VA')


def _positive_video_area(value: str) -> bool:
    try:
        number = float(value)
    except ValueError:
        return False
    return math.isfinite(number) and number > 0


def _rocm_output_size(req: 'VideoGenReq') -> str:
    # Browser presets submit an empty size. API users may supply only size,
    # leaving the Pydantic defaults for aspect and mp in place.
    return (_parse_custom_size(req.size, min_side=256, max_side=2560) if req.size else '') or resolve_video_size(req.aspect, req.mp, req.size)


# The catalog's alternate Pika HD export is distilled for eight steps.
# Only the six-step Ref2VA file uses this baked-scale LCM recipe.
_ROCM_PIKA_NAME = next(c['filename'] for c in MODEL_CATALOG if c['id'] == 'lora_pika_ref2va_6step')


def _rocm_pika_files(scan: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in scan.get('available_loras', []) if item.get('role') == 'ref2va'
            and Path(item['filename']).name.lower() == _ROCM_PIKA_NAME.lower()]


def _rocm_lightx2v_files(scan: dict[str, Any]) -> list[dict[str, Any]]:
    # Resolve the two known v1.0 exports only. Other FL2VA accelerators
    # need their own sampler and schedule. Keep nested and fallback paths.
    entry = next(c for c in MODEL_CATALOG if c['id'] == 'lora_lightx2v_fl2va_8step')
    names = [entry['filename'], *entry.get('alt_filenames', [])]
    return [item for name in names for item in scan.get('available_loras', [])
            if item.get('role') == 'fl2va' and Path(item['filename']).name.lower() == name.lower()]


# The measured gfx1100 LightX2V recipe is opt-in and scoped to one child.
# Never set process-wide variables or apply this approximate attention to
# other workflows. An empty value removes an inherited override in run_cmd.
ROCM_SWAP_PREVIEW_MAX_FRAMES = 124
ROCM_SWAP_MIN_FRAMES = 5
ROCM_SWAP_MAX_GRID_FRAMES = 1024
ROCM_SWAP_TEXT_ENCODER = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
ROCM_SWAP_CLI = "remake-swap"
ROCM_SWAP_SUPPORTED_ATTENTION = ("bf16", "bf16-wmma", "int8", "ck-int8-tiled")
ROCM_SWAP_ENGINE_ORDER = ("ref2va", "viggle_swap", "viggle_edit")
# Per-mode ROCm contract. Only modes listed by doctor `swap_engines` and
# backed by their own installed INT4 checkpoint (and Pika Flex LoRA for
# Ref2VA) are opened. `viggle_swap` keeps the original W02 command line
# (no `--swap-engine` flag).
ROCM_SWAP_ENGINE_SPECS: dict[str, dict[str, Any]] = {
    "viggle_swap": {
        "label": "Viggle 换人",
        "workflow": "Viggle Remake Swap",
        "checkpoints": ("viggle-remake-swap-int4.safetensors",),
        "role": "remake_swap",
        "explicit_flag": False,
        "six_step_swap": True,
        "fit_exact": True,
        "pika_lora": False,
        "allow_extra_refs": False,
        "allow_pins": False,
        "max_refs": 1,
    },
    "ref2va": {
        "label": "Ref2VA 经典换人",
        "workflow": "Ref2VA Classic Swap",
        "checkpoints": ("minimax-h3-ref2va-int4.safetensors",),
        "role": "ref2va",
        "explicit_flag": True,
        "six_step_swap": False,
        "fit_exact": False,
        "pika_lora": True,
        "allow_extra_refs": True,
        "allow_pins": False,
        "max_refs": 9,
    },
    "viggle_edit": {
        "label": "Viggle Edit",
        "workflow": "Viggle Remake Edit",
        "checkpoints": ("viggle-remake-edit-int4.safetensors",),
        "role": "remake_edit",
        "explicit_flag": True,
        "six_step_swap": False,
        "fit_exact": True,
        "pika_lora": False,
        "allow_extra_refs": True,
        "allow_pins": True,
        "max_refs": 16,
    },
}
# Per-child environment only for the experimental ROCm remake-swap worker.
# Never put these into _tela_runtime_env or os.environ: other workflows stay clean.
_ROCM_SWAP_ENV = {
    'TELA_SWAP_MEMORY': 'compact+1536',
    'TELA_VIDEO_CHUNK': 'auto',
    'TELA_VIDEO_GEMM': 'rank4x4',
}


def _rocm_swap_env() -> dict[str, str]:
    return dict(_ROCM_SWAP_ENV)


_ROCM_LIGHTX_SOL_ENV = {
    'TELA_VIDEO_GEMM':'panels-qs', 'TELA_VIDEO_CHUNK':'4096', 'TELA_VIDEO_CK_COMPACT':'3',
    'TELA_VIDEO_REUSE_V':'1', 'TELA_VIDEO_PINNED':'1', 'TELA_VIDEO_LORA_GEMM':'vector128',
    'TELA_VIDEO_ROPE':'wave', 'TELA_VIDEO_LORA_TRANSFER':'separate', 'TELA_VIDEO_PROFILE':'1',
    'TELA_VIDEO_SCALAR':'', 'TELA_BLOCK_TRACE':'', 'TELA_SYNC_BLOCK':'', 'TELA_PROMPT_CACHE_DIR':'',
}


def _rocm_video_env(eff: dict[str, Any]) -> dict[str, str]:
    """Per-render only. Keep the measured SOL preset intact unless explicitly overridden."""
    env = dict(_ROCM_LIGHTX_SOL_ENV) if eff.get('rocm_lightx_sol') else {}
    if eff.get('rocm_vae_ck'):
        env['TELA_VIDEO_VAE_ATTN'] = 'ck-int8'
    if eff.get('rocm_lora_wmma'):
        env['TELA_VIDEO_LORA_GEMM'] = 'wmma-bf16'
    return env


_ROCM_UPSCALE_MODEL = "relayvsr"
_ROCM_UPSCALE_QUANT_MODES = ("auto", "int8", "bf16")
_ROCM_UPSCALE_PIX_FMTS = ("yuv420p", "yuv444p")


def _rocm_video_upscale_capability(doc: dict[str, Any]) -> dict[str, Any] | None:
    """Return the standalone RelayVSR video capability only when every contract flag matches.

    Legacy engines report ``capabilities.upscale=false`` and no ``video_upscale``
    object.  A capability advertising chained, image or SeedVR2 support is not
    the standalone RelayVSR contract this compiler can execute.
    """
    caps = doc.get("capabilities") if isinstance(doc, dict) else None
    if not isinstance(caps, dict):
        return None
    vu = caps.get("video_upscale")
    if not isinstance(vu, dict):
        return None
    if vu.get("available") is not True or vu.get("target") != "video":
        return None
    models = vu.get("models")
    if not isinstance(models, list) or _ROCM_UPSCALE_MODEL not in models:
        return None
    if vu.get("standalone") is not True:
        return None
    if vu.get("chained") is not False or vu.get("image") is not False or vu.get("seedvr2") is not False:
        return None
    return vu


def _rocm_workflow_supported(caps: dict[str, Any] | None, kind: str) -> bool:
    """Whether the ROCm engine declares the workflow kind (video_upscale for standalone upscale)."""
    caps = caps if isinstance(caps, dict) else {}
    if kind == "upscale":
        return _rocm_video_upscale_capability({"capabilities": caps}) is not None
    return bool(caps.get(kind))


def _rocm_upscale_capability_scales(vu: dict[str, Any] | None) -> list[int]:
    raw = vu.get("scales") if isinstance(vu, dict) else None
    out: list[int] = []
    if isinstance(raw, list):
        for value in raw:
            if isinstance(value, bool):
                continue
            try:
                iv = int(value)
            except (TypeError, ValueError):
                continue
            if iv in (2, 4) and iv not in out:
                out.append(iv)
    return out


def _rocm_upscale_record_scale(rec: dict[str, Any], key: str) -> int:
    try:
        val = int(rec.get(key) or 0)
    except (TypeError, ValueError):
        val = 0
    if val in (2, 4):
        return val
    name = str(rec.get("filename") or "").lower()
    return 4 if ("x4" in name or "_4x" in name) else 2


def _rocm_relayvsr_checkpoint(scan: dict[str, Any], scale: int) -> dict[str, Any] | None:
    for rec in scan.get("available_upscalers") or []:
        if not isinstance(rec, dict):
            continue
        if str(rec.get("family") or "").lower() != "relayvsr":
            continue
        if rec.get("compatible") is False:
            continue
        if _rocm_upscale_record_scale(rec, "scale_factor") == int(scale):
            return rec
    return None


def _rocm_relayvsr_vae(scan: dict[str, Any], scale: int) -> dict[str, Any] | None:
    for rec in scan.get("available_upscaler_vaes") or []:
        if not isinstance(rec, dict):
            continue
        if str(rec.get("family") or "").lower() != "relayvsr":
            continue
        key = "upscale_factor" if rec.get("upscale_factor") is not None else "scale_factor"
        if _rocm_upscale_record_scale(rec, key) == int(scale):
            return rec
    return None


def _rocm_upscale_asset_token(rec: dict[str, Any], records: list[dict[str, Any]]) -> str:
    """Prefer the bare filename for primary top-level files, absolute path for nested/fallback files."""
    filename = str(rec.get("filename") or "").replace("\\", "/")
    abs_path = str(rec.get("abs_path") or "").replace("\\", "/")
    if not filename:
        return abs_path
    if "/" in filename or rec.get("from_fallback"):
        return abs_path or filename
    resolved = resolve_model_cli_spec(filename, records)
    return str(resolved or filename).replace("\\", "/")


def _compile_rocm_upscale(
    req: 'UpscaleReq',
    cfg: dict[str, Any],
    doc: dict[str, Any],
    *,
    out_path_str: str = "<auto>",
    is_preview: bool = False,
) -> dict[str, Any]:
    """Standalone ROCm RelayVSR video upscale compiler (`tela render -i VIDEO --upscaler ... -o NEW.mp4`).

    The ROCm standalone whitelist rejects `--preview`, `--preview-dir`, `--prompt`,
    `--checkpoint`, `--gpu-limit`, `--spill-dir` and every chained-generation flag.
    This compiler emits only flags accepted by the native RelayVSR contract and
    reports conflicts with readable messages instead of passing unsupported options.
    """
    conflicts: list[dict[str, Any]] = []

    def require(ok: Any, cid: str, detail: str, layer: str = "L0") -> None:
        if not ok:
            _add_conflict(conflicts, cid=cid, layer=layer, severity="error", hard=True, message=detail)

    vu = _rocm_video_upscale_capability(doc)
    if not vu:
        require(False, "rocm_workflow_missing",
                "当前 ROCm 引擎不支持独立视频超分（需要声明 video_upscale 的 RelayVSR 独立超分能力）；CUDA 版超分不受影响。")
        return {
            "ok": False,
            "cmd": [],
            "cmd_display": "",
            "effective": {"upscaler": "", "upscaler_family": "", "scale": 2.0, "gpu_limit": 0,
                          "gpu_device": int(doc.get("gpu_device") or 0), "gpu_count": int(doc.get("gpu_count") or 1)},
            "vram_plan": {"level": "err", "summary": "当前 ROCm 引擎不支持独立视频超分（需要声明 video_upscale 的 RelayVSR 独立超分能力）；CUDA 版超分不受影响。"},
            "conflicts": conflicts,
            "model_conflicts": [],
            "has_errors": True,
            "has_hard_errors": True,
            "has_warnings": False,
        }

    require(doc.get("hip_device_ok") is not False, "rocm_device_missing", "未找到所选 HIP 设备。")

    models_dir = str(cfg.get("models_dir") or "")
    extra_roots = app_attr("_fallback_model_roots", _fallback_model_roots)(cfg, doc)
    scan = app_attr("scan_models_directory", _scan_models_directory)(
        Path(models_dir) if models_dir else None,
        gpu_cc=0,
        extra_roots=extra_roots,
        tela_version=str(doc.get("tela_version") or ""),
    )

    raw_up = str(req.upscaler or "").strip()
    low_up = raw_up.lower() or "relayvsr"
    if low_up in ("", "off", "none"):
        low_up = "relayvsr"
    is_seedvr2 = "seedvr2" in low_up
    if is_seedvr2:
        require(False, "rocm_video_upscale_engine",
                "ROCm 独立视频超分仅支持 RelayVSR（relayvsr / relayvsr-x2 / relayvsr-x4 或已安装的 RelayVSR 权重）；SeedVR2 请使用 CUDA 版。")

    matched_by_name: dict[str, Any] | None = None
    raw_norm = raw_up.replace("\\", "/").lower()
    raw_base = Path(raw_norm).name if raw_norm else ""
    for rec in scan.get("available_upscalers") or []:
        if not isinstance(rec, dict) or str(rec.get("family") or "").lower() != "relayvsr":
            continue
        fn = str(rec.get("filename") or "").replace("\\", "/").lower()
        ap = str(rec.get("abs_path") or "").replace("\\", "/").lower()
        if raw_norm and (raw_norm == fn or raw_norm == ap or raw_base == Path(fn).name):
            matched_by_name = rec
            break

    try:
        raw_scale = float(req.scale if req.scale is not None else 2.0)
    except (TypeError, ValueError):
        raw_scale = float("nan")
    scale_ok = math.isfinite(raw_scale) and abs(raw_scale - round(raw_scale)) < 1e-6 and int(round(raw_scale)) in (2, 4)
    if not scale_ok:
        require(False, "rocm_video_upscale_scale",
                f"ROCm 独立视频超分仅支持 2× 或 4×，当前倍率：{req.scale}。")
        req_scale = 2
    else:
        req_scale = int(round(raw_scale))

    want_scale = 2
    if matched_by_name is not None:
        want_scale = _rocm_upscale_record_scale(matched_by_name, "scale_factor")
        if scale_ok and req_scale != want_scale:
            require(False, "rocm_video_upscale_scale",
                    f"所选 RelayVSR 权重为 ×{want_scale}，与请求倍率 ×{req_scale} 不一致；请选择匹配的引擎和倍率。")
    elif low_up in ("relayvsr", "relayvsr-x2", "relayvsr_x2", "relayvsr-x4", "relayvsr_x4"):
        is_named_x4 = low_up in ("relayvsr-x4", "relayvsr_x4")
        is_named_x2 = low_up in ("relayvsr-x2", "relayvsr_x2")
        if is_named_x4:
            want_scale = 4
            if scale_ok and req_scale != 4:
                require(False, "rocm_video_upscale_scale",
                        "RelayVSR ×4 固定为 4×，请将倍率设为 4×。")
        elif is_named_x2:
            want_scale = 2
            if scale_ok and req_scale != 2:
                require(False, "rocm_video_upscale_scale",
                        "RelayVSR ×2 固定为 2×，4× 请选择 RelayVSR ×4。")
        else:
            # `relayvsr` defaults to x2; scale=4 keeps legacy explicit x4 requests executable.
            want_scale = 4 if (scale_ok and req_scale == 4) else 2
    elif not is_seedvr2:
        require(False, "rocm_video_upscale_engine",
                f"不支持的超分引擎或模型：{raw_up}；ROCm 仅支持 RelayVSR。")

    cap_scales = _rocm_upscale_capability_scales(vu)
    if cap_scales:
        require(want_scale in cap_scales, "rocm_video_upscale_scale",
                f"当前 ROCm 引擎未声明 ×{want_scale} 超分倍率（scales={cap_scales}）。")
    else:
        require(False, "rocm_video_upscale_scale",
                "当前 ROCm 引擎未声明 video_upscale.scales 超分倍率。")

    q_low = str(req.quant if req.quant is not None else "int8").strip().lower() or "auto"
    allowed_quant_raw = vu.get("quant")
    allowed_quant = ([str(x).lower() for x in allowed_quant_raw if isinstance(x, str)]
                     if isinstance(allowed_quant_raw, list) and allowed_quant_raw else list(_ROCM_UPSCALE_QUANT_MODES))
    require(q_low in _ROCM_UPSCALE_QUANT_MODES and q_low in allowed_quant, "rocm_video_upscale_quant",
            f"当前 ROCm 引擎不支持权重精度 {q_low}；可用：auto、int8、bf16。")

    ckpt_rec = (
        matched_by_name
        if matched_by_name is not None
        and _rocm_upscale_record_scale(matched_by_name, "scale_factor") == want_scale
        else _rocm_relayvsr_checkpoint(scan, want_scale)
    )
    vae_rec = _rocm_relayvsr_vae(scan, want_scale)
    label = f"RelayVSR ×{want_scale}"
    if not ckpt_rec:
        require(False, "upscaler_ckpt_missing",
                f"未检测到 `{label}` 超分模型权重，请在「模型管家」一键下载配套超分包。", layer="L1")
    elif not vae_rec:
        vae_label = f"RelayVSR ×{want_scale} Flash VAE"
        require(False, "upscaler_vae_missing",
                f"已检测到超分模型，但缺少配套 `{vae_label}`，请在「模型管家」补全对应 VAE。", layer="L1")

    if ckpt_rec and q_low == "bf16":
        precision = str(ckpt_rec.get("precision") or "").lower()
        if precision == "int8" or (precision not in ("bf16", "fp16") and not ckpt_rec.get("supports_bf16_optout")):
            require(False, "upscaler_prequant_no_bf16",
                    "预压制 INT8 超分权重不支持 `:quant=bf16` 回退。")

    in_raw = str(req.input_path or "").strip()
    if not in_raw:
        if not is_preview:
            require(False, "upscale_input_missing", "请先选择要超分的输入视频或图片文件。")
        in_arg = "<input_video>"
    else:
        if not _is_video_path(in_raw):
            require(False, "rocm_video_upscale_input",
                    "ROCm 独立视频超分仅支持视频输入（MP4 / MOV / MKV / WEBM / AVI），图片及其他文件请使用 CUDA 版超分。")
        elif not is_preview and not Path(in_raw).is_file():
            require(False, "upscale_input_not_found", f"找不到输入文件：{in_raw}")
        if in_raw.startswith("--"):
            require(False, "rocm_video_upscale_input", "输入视频路径不能以 -- 开头。")
        in_arg = in_raw

    out_raw = str(out_path_str or "").strip()
    validate_out = bool(out_raw and out_raw != "<auto>")
    if validate_out:
        out_arg = out_raw
        if Path(out_arg).suffix.lower() != ".mp4":
            require(False, "rocm_video_upscale_output", "ROCm 独立视频超分输出必须为新的 .mp4 文件。")
        if in_raw and in_raw == out_arg:
            require(False, "rocm_video_upscale_output", "输出路径不能与输入视频相同。")
    else:
        out_arg = "outputs/upscales/preview.mp4" if is_preview else "outputs/upscales/output.mp4"

    extra_raw = str(req.extra_args or "").strip()
    if extra_raw:
        tokens = parse_extra_cli_args(extra_raw) or extra_raw.split()
        token_text = " ".join(tokens)
        require(False, "rocm_video_upscale_extra",
                f"ROCm 独立视频超分不支持附加 CLI 参数（{token_text}）；--preview / --prompt / --checkpoint 等不兼容参数不会被传给引擎。")

    unsupported_seedvr2: list[str] = []
    if str(req.color_fix or "lab").strip().lower() != "lab":
        unsupported_seedvr2.append(f"color_fix={req.color_fix}")
    if int(req.batch_size or 0) != 0:
        unsupported_seedvr2.append(f"batch_size={req.batch_size}")
    if int(req.overlap if req.overlap is not None else 2) != 2:
        unsupported_seedvr2.append(f"overlap={req.overlap}")
    if int(req.tile or 0) != 0:
        unsupported_seedvr2.append(f"tile={req.tile}")
    if int(req.tile_overlap if req.tile_overlap is not None else 64) != 64:
        unsupported_seedvr2.append(f"tile_overlap={req.tile_overlap}")
    if abs(float(req.noise if req.noise is not None else 1.0) - 1.0) > 1e-6:
        unsupported_seedvr2.append(f"noise={req.noise}")
    if unsupported_seedvr2:
        require(False, "rocm_video_upscale_seedvr2",
                f"ROCm RelayVSR 不支持 SeedVR2 专用参数：{', '.join(unsupported_seedvr2)}。请恢复默认值。")

    try:
        detail = float(1.0 if req.detail is None else req.detail)
    except (TypeError, ValueError):
        detail = float("nan")
    if not math.isfinite(detail) or not (0.0 <= detail <= 1.0):
        require(False, "rocm_video_upscale_detail", "RelayVSR 细节强化 detail 需为 0–1 之间的数字。")
        detail = 1.0

    try:
        interval_raw = req.interval if req.interval is not None else 15
        interval = int(interval_raw)
        interval_ok = not isinstance(interval_raw, bool) and float(interval_raw) == interval and interval >= 1
    except (TypeError, ValueError):
        interval = 15
        interval_ok = False
    if not interval_ok:
        require(False, "rocm_video_upscale_interval", "RelayVSR 关键帧步距 interval 必须为不小于 1 的整数。")
        interval = 15

    crf_raw = req.crf if req.crf is not None else 16
    try:
        crf_val = int(crf_raw)
        crf_ok = not isinstance(crf_raw, bool) and float(crf_raw) == crf_val and 0 <= crf_val <= 51
    except (TypeError, ValueError):
        crf_val = 16
        crf_ok = False
    if not crf_ok:
        require(False, "rocm_video_upscale_format", "CRF 需为 0–51 的整数。")
        crf_val = 16

    pix = str(req.pix_fmt or "yuv420p").strip().lower()
    allowed_pix_raw = vu.get("pix_fmt")
    allowed_pix = ([str(x).lower() for x in allowed_pix_raw if isinstance(x, str)]
                   if isinstance(allowed_pix_raw, list) and allowed_pix_raw else list(_ROCM_UPSCALE_PIX_FMTS))
    if pix not in _ROCM_UPSCALE_PIX_FMTS or pix not in allowed_pix:
        require(False, "rocm_video_upscale_format",
                f"当前 ROCm 引擎不支持像素格式 {pix}；仅支持 yuv420p / yuv444p。")
        pix = "yuv420p"

    seed_raw = req.seed if req.seed is not None else -1
    try:
        seed_val = int(seed_raw)
        seed_ok = not isinstance(seed_raw, bool) and float(seed_raw) == seed_val and -1 <= seed_val <= (1 << 64) - 1
    except (TypeError, ValueError):
        seed_val = -1
        seed_ok = False
    if not seed_ok:
        require(False, "rocm_video_upscale_seed", "随机种子需为 -1 或非负整数。")
        seed_val = -1

    gpu_limit_raw = req.gpu_limit if req.gpu_limit is not None else cfg.get("gpu_limit", 0)
    try:
        gpu_limit = int(gpu_limit_raw or 0)
    except (TypeError, ValueError):
        gpu_limit = 0
    if gpu_limit != 0:
        require(False, "rocm_video_upscale_gpu_limit",
                "ROCm 独立视频超分不支持 --gpu-limit，请关闭 GPU 占用上限。")
        gpu_limit = 0

    ffmpeg = app_attr("find_tool", _find_tool)("ffmpeg")
    ffprobe = app_attr("find_tool", _find_tool)("ffprobe")
    require(bool(ffmpeg), "rocm_video_upscale_ffmpeg", "请安装包含 libx264 与 AAC 的 FFmpeg。")
    require(bool(ffprobe), "rocm_video_upscale_ffprobe", "需要 ffprobe 读取并核对输入/输出视频。")

    policy = cfg.get("vram_policy", "auto")
    mode = cfg.get("vram_budget_mode", "recommended")
    vram_budget = ""
    if mode == "custom" and cfg.get("vram_budget_custom_gb"):
        vram_budget = _format_vram_budget_gb(float(cfg["vram_budget_custom_gb"]))
    elif mode == "low" or policy == "low_vram":
        vram_budget = compute_vram_budget_presets(float(doc.get("vram_total_gb") or 0))["low_flag"]
    if vram_budget and vu.get("vram_budget") is False:
        require(False, "rocm_video_upscale_vram_budget",
                "当前 ROCm 引擎不支持 --vram-budget。")

    ckpt_token = _rocm_upscale_asset_token(ckpt_rec, scan.get("available_upscalers") or []) if ckpt_rec else ""
    if not ckpt_token:
        ckpt_token = "relayvsr-x4" if want_scale == 4 else "relayvsr"
    spec_parts = [ckpt_token, f"x{want_scale}"]
    if q_low == "bf16":
        spec_parts.append("quant=bf16")
    if abs(detail - 1.0) > 1e-3:
        spec_parts.append(f"detail={detail:g}")
    if interval != 15:
        spec_parts.append(f"interval={interval}")
    upscaler_spec = ":".join(spec_parts)

    vae_token = _rocm_upscale_asset_token(vae_rec, []) if vae_rec else ""
    ram_flags = compute_ram_budget_flags(cfg, spill_dir_supported=False)
    dev_flags = app_attr("_device_cli_flags", _device_cli_flags)(doc, cfg)
    models_args = (["--models", models_dir.replace("\\", "/")] if models_dir and not extra_roots else [])
    cmd: list[str] = [str(_tela_exe()), "render", *dev_flags, "-i", in_arg, "--upscaler", upscaler_spec, *models_args]
    if vae_token:
        cmd += ["--vae", vae_token]
    if vram_budget:
        cmd += ["--vram-budget", vram_budget]
    cmd += ram_flags
    cmd += ["--ffmpeg", str(ffmpeg or "ffmpeg"), "--ffprobe", str(ffprobe or "ffprobe")]
    if crf_val != 16:
        cmd += ["--crf", str(crf_val)]
    if pix != "yuv420p":
        cmd += ["--pix-fmt", pix]
    if seed_val >= 0:
        cmd += ["--seed", str(seed_val)]
    cmd += ["-o", out_arg]

    summary = f"ROCm 独立视频超分 (RelayVSR {want_scale}×)" + (f" · 显存预算 {vram_budget}" if vram_budget else "")
    eff = {
        "upscaler": upscaler_spec,
        "upscaler_family": "relayvsr",
        "scale": float(want_scale),
        "quant": q_low,
        "detail": detail,
        "interval": interval,
        "vae": vae_token,
        "crf": crf_val,
        "pix_fmt": pix,
        "seed": seed_val,
        "gpu_limit": gpu_limit,
        "gpu_device": int(doc.get("gpu_device") or 0),
        "gpu_count": int(doc.get("gpu_count") or 1),
        "vram_budget": vram_budget,
        "rocm_video_upscale": True,
    }
    return {
        "ok": not conflicts,
        "cmd": cmd,
        "cmd_display": _format_cmd_display(cmd),
        "effective": eff,
        "vram_plan": {
            "level": "err" if conflicts else "ok",
            "summary": summary,
            "vram_total_gb": float(doc.get("vram_total_gb") or 0.0),
            "vram_free_gb": float(doc.get("vram_free_gb") or 0.0),
            "vram_budget": vram_budget,
            "commit_tight": False,
            "use_window": False,
        },
        "conflicts": conflicts,
        "model_conflicts": [],
        "has_errors": bool(conflicts),
        "has_hard_errors": bool(conflicts),
        "has_warnings": False,
    }


def _compile_rocm_video(req: 'VideoGenReq', cfg: dict[str, Any], doc: dict[str, Any],
                        output: str, prompt: str, negative: str, preview: bool) -> dict[str, Any]:
    """Only emit flags implemented by the installed native H3 video engine."""
    conflicts = []
    def require(ok, cid, detail):
        if not ok:
            _add_conflict(conflicts, cid=cid, layer='L0', severity='error', hard=True, message=detail)

    caps = doc.get('capabilities') or {}
    require(caps.get('video') and caps.get('text_to_video'), 'rocm_video_missing', '请更新支持文生视频的 ROCm 引擎。')
    require(doc.get('hip_device_ok') is not False, 'rocm_device_missing', '未找到所选 HIP 设备。')
    role, visual_flags, workflow = _rocm_video_inputs(req, caps, preview, require)
    require(req.audio_mode in ('none', 'generate', 'auto'), 'rocm_video_audio', '音频模式仅支持生成或静音。')
    audio = 'none' if req.audio_mode == 'none' else 'generate'
    require(audio == 'none' or caps.get('video_audio'), 'rocm_video_audio_missing', '当前引擎只支持静音视频。')
    preset = req.rocm_video_preset
    fast = preset in ('lightx-fast', 'czx15-fast', 'pika-fast')
    czx = preset in ('czx15', 'czx15-fast')
    require(fast or preset in ('', 'czx15'), 'rocm_preset', '当前 ROCm 引擎不支持所选视频路线。')
    require(not preset or not (req.rocm_lightx_sol or req.rocm_lora_wmma or req.rocm_vae_ck),
            'rocm_preset_mixed', '请选择一条视频推理路线。')
    turbo = req.lora not in ('', 'auto', 'none')
    pika = req.lora == 'auto_pika' or Path(req.lora.replace('\\', '/')).name.lower() == _ROCM_PIKA_NAME.lower()
    sampler = 'lcm' if pika else 'euler'
    cache = req.step_cache or 'off'
    caching = cache in ('tea', 'taylor')
    taylor = cache == 'taylor'
    alpha = req.step_cache_alpha if req.step_cache_alpha is not None else -0.15
    require((taylor and math.isfinite(alpha) and -1 <= alpha <= 2) or (not taylor and req.step_cache_alpha is None),
            'rocm_video_alpha', '仅 Taylor 支持预测系数，范围为 -1 到 2。')
    caches = caps.get('video_step_cache')
    threshold = (req.step_cache_thresh if req.step_cache_thresh is not None else 0.15) if caching else None
    require(req.lora2 in ('', 'none') and not req.extra_loras and req.dwd_adapter in ('', 'none')
            and not req.dials and req.controlnet in ('', 'off'), 'rocm_video_adapter',
            'ROCm 视频仅支持单个 LightX2V 或 Pika Flex 加速模型。请关闭其他适配器和控制模型。')
    require(cache == 'off' or (caching and isinstance(caches, list) and cache in caches),
            'rocm_video_cache', '当前引擎不支持所选的步间缓存。')
    # Validate after conversion to the native CLI's f32, including underflow.
    threshold_f32 = ctypes.c_float(threshold).value if caching else 0.0
    require((caching and math.isfinite(threshold_f32) and threshold_f32 > 0)
            or (not caching and req.step_cache_thresh is None), 'rocm_video_threshold',
            '仅 TeaCache 和 Taylor 支持阈值，阈值必须是有限正数。')
    require(req.sampler in ('', 'auto', sampler) and (not req.knots.strip() or
            (pika and not req.steps and req.knots.strip() == PIKA_6STEP_KNOTS) or
            (czx and not req.steps and req.knots.strip() == CZX_15STEP_KNOTS))
            and req.spark_mode in ('auto', 'off') and req.window_mode in ('auto', 'off') and '||' not in req.prompt,
            'rocm_video_sampling', 'Pika Flex 请选择 LCM，其他模式请选择 Euler。请关闭自定义 Sigmas、分窗和 Spark。')
    require(req.upscaler in ('', 'off') and req.latent_upscaler in ('', 'off') and req.color_match == 'off',
            'rocm_video_post', 'ROCm 视频暂不支持串联超分、潜空间二采或全图调色。')
    # Older ROCm engines always used BF16 and did not accept an attention flag.
    advertised = caps.get('video_attention')
    attention_modes = [v for v in ('bf16', 'bf16-wmma') if isinstance(advertised, list) and v in advertised]
    gfx11 = str(doc.get('gpu_arch','')).split(':')[0] == 'gfx1100'
    def supports(field, value):
        return gfx11 and isinstance(caps.get(field),list) and value in caps[field]
    require(not req.rocm_vae_ck or supports('video_vae_attention','ck-int8'), 'rocm_video_vae_ck',
            '快速解码需要支持 CK INT8 视频 VAE 的 gfx1100 引擎。')
    require(not req.rocm_lora_wmma or (turbo and supports('video_lora_gemm','wmma-bf16')),
            'rocm_video_lora_wmma', 'WMMA 快速分支需要已启用的蒸馏模型和兼容的 gfx1100 引擎。')
    attention_modes.extend(v for v in ('ck-int8-tiled','ck-sol-tiled') if supports('video_attention',v))
    attention = req.attn_quant
    if fast:
        if preset == 'lightx-fast':
            require(turbo and not pika and gfx11 and caps.get('video_lightx_fast') is True
                    and attention in ('auto','ck-sol-tiled'), 'rocm_fast_build',
                    'LightX2V 快速版需要兼容的 gfx1100 引擎和八步模型。')
        else:
            capability = 'video_czx15_fast' if czx else 'video_pika_fast'
            require((not turbo if czx else pika) and caps.get(capability) is True
                    and supports('video_attention', 'ck-int8-tiled')
                    and supports('video_attention', 'ck-sol-tiled')
                    and attention in ('auto', 'ck-sol-tiled'), 'rocm_fast_recipe',
                    '快速版需要匹配的推理路线和支持稠密预热、稀疏注意力的 gfx1100 引擎。')
        attention = 'ck-sol-tiled'
    if req.rocm_lightx_sol:
        require(turbo and not pika and caps.get('video_lightx2v_fl2va_8step') is True
                and gfx11
                and (doc.get('tela_caps') or {}).get('rocm_ck_sol_tiled') is True
                and attention in ('auto','ck-sol-tiled'),
                'rocm_lightx_sol', 'SOL 快档需要 gfx1100、LightX2V 和支持 CK SOL Tiled 的引擎。')
        attention_modes.append('ck-sol-tiled')
        attention = 'ck-sol-tiled'
    require(attention == 'auto' or attention in (attention_modes or ['bf16']),
            'rocm_video_attention', '当前引擎不支持所选的视频注意力模式。')
    require(req.dit_quant in ('auto', 'w4a8', 'int4')
            and req.vae_dec_quant in ('auto','int8') and req.cuda_graph in ('off','auto')
            and _normalize_text_quant(cfg.get('text_quant') or 'auto') in ('auto','int8'),
            'rocm_video_precision', '请选择分组 INT4 底座、INT8 文本塔和 INT8 视频 VAE。')
    require(not req.extra_args.strip(), 'rocm_video_extra', 'ROCm 视频请使用已支持的表单参数。')
    require(preview or req.prompt.strip(), 'rocm_video_prompt', '请输入视频提示词。')
    require(0 <= req.steps <= 1000 and math.isfinite(req.cfg) and req.cfg >= 1 and
            ((req.cfg > 1) == bool(req.prompt_neg.strip())), 'rocm_video_cfg',
            '步数须为 1–1000 或自动。CFG 大于 1 时请填写负向提示词，CFG 为 1 时请留空。')
    require(0 <= req.crf <= 51 and req.pix_fmt in ('yuv420p','yuv444p'), 'rocm_video_format', '请检查 CRF 和色彩格式。')
    shift = req.shift.strip() or ('12/3' if pika or czx else '6/3')
    try:
        sv, sa = map(float, shift.split('/'))
        valid_shift = all(math.isfinite(v) and v > 0 for v in (sv,sa))
    except ValueError:
        valid_shift = False
    require(valid_shift, 'rocm_video_shift', '请填写两项正数偏移，例如 6/3。')
    try:
        frames = _rocm_video_frames(req.seconds)
    except ValueError as exc:
        require(False, 'rocm_video_seconds', str(exc))
        frames = 0
    size = _rocm_output_size(req)
    if req.size or req.aspect == 'custom' or req.mp == 'custom':
        require(bool(_parse_custom_size(req.size, min_side=256, max_side=2560)), 'rocm_video_size', '自定义尺寸需填写宽和高。')
    w,h = map(int,size.split('x'))
    padded, _ = _calc_h3_tail_pad_frames(frames)
    rows = ((padded - 5) // 17 * 5 + 2) * (w // 32) * (h // 32) + 2 * ((padded * 5 + 1) // 3)
    if role == 'fl2va':
        rows += len(visual_flags) // 2 * (w // 32) * (h // 32)
    require(rows <= 65023, 'rocm_video_rows', '视频序列超过当前引擎容量，请降低尺寸或时长。')
    models = cfg.get('models_dir', '')
    scan = app_attr("scan_models_directory", _scan_models_directory)(Path(models) if models else None, gpu_cc=0,
            extra_roots=app_attr("_fallback_model_roots", _fallback_model_roots)(cfg, doc), tela_version=doc.get('tela_version', ''))
    def select(name, records):
        if name in ('','auto'):
            return records[0] if records else {}
        return next((r for r in records if name in (r.get('filename'),r.get('abs_path'))), {})
    steps = req.steps or (15 if czx else 6 if pika else 8 if turbo else 25)
    adapter = {}
    if czx:
        require(caps.get('video_czx15') is True and not turbo and role != 'ref2va' and steps == 15
                and req.cfg == 1 and valid_shift and (sv,sa) == (12,3) and not caching,
                'rocm_czx15', 'CZX 曲线需要支持该路线的引擎、FL2VA 底座、Euler 15 步、CFG 1 和 Shift 12/3，不加载 LoRA 或步间缓存。')
        role = 'fl2va'
    elif pika:
        require(caps.get('video_pika_ref2va_6step') is True,
                'rocm_video_pika_build', '请更新支持 Pika Flex 的 ROCm 引擎。')
        require(role == 'ref2va' and bool(visual_flags) and steps == 6 and req.cfg == 1 and valid_shift
                and (sv, sa) == (12, 3) and not caching and req.lora_mode in ('', 'auto', 'branch')
                and 0 < req.lora_strength <= 2 and ctypes.c_float(req.lora_strength).value > 0,
                'rocm_video_pika_recipe',
                'Pika Flex 仅支持 Ref2VA、LCM 6 步、Shift 12/3、CFG 1、Branch，强度须大于 0 且不超过 2。请关闭步间缓存。')
        role = 'ref2va'
        adapter = select('auto' if req.lora == 'auto_pika' else req.lora, _rocm_pika_files(scan))
        require(adapter, 'rocm_video_pika_file', '请选择已安装的 Pika Flex Ref2VA 6 步 v1 BF16 加速模型。')
    elif turbo:
        require(caps.get('video_lightx2v_fl2va_8step') is True,
                'rocm_video_lightx_build', '请更新支持 LightX2V 的 ROCm 引擎。')
        require(role != 'ref2va' and steps == 8 and req.cfg == 1 and valid_shift and (sv, sa) == (6, 3)
                and not caching and req.lora_mode in ('', 'auto', 'branch') and 0 < req.lora_strength <= 2
                and ctypes.c_float(req.lora_strength / 16).value > 0,
                'rocm_video_lightx_recipe',
                'LightX2V 仅支持 FL2VA、Euler 8 步、Shift 6/3、CFG 1、Branch，强度须大于 0 且不超过 2。请关闭步间缓存。')
        role = 'fl2va'
        adapter = select('auto' if req.lora == 'auto_lightx2v' else req.lora, _rocm_lightx2v_files(scan))
        require(adapter, 'rocm_video_lightx_file', '请选择已安装的 LightX2V FL2VA 8 步 v1.0 BF16 加速模型。')
    video_dits = [d for d in _rocm_video_dits(scan) if not role or d['role'] == role]
    dit = select(req.checkpoint, video_dits)
    te = select(req.text_encoder, [x for x in scan.get('available_text_encoders', []) if x.get('precision') == 'int8'])
    catalog = {c['id']: c for c in scan.get('catalog', []) if c.get('installed')}
    needed = {'fl2va': 'FL2VA', 'ref2va': 'Ref2VA'}.get(role, 'FL2VA 或 Ref2VA')
    require(dit, 'rocm_video_dit', f'{workflow} 需要已安装的 {needed} 分组 INT4 视频底座，建议选择自动。')
    require(te, 'rocm_video_text', '需要已安装的 Qwen3-VL INT8 文本编码器。')
    require('video_vae_int8' in catalog, 'rocm_video_vae', '需要 INT8 ConvRot 视频 VAE。')
    require(audio == 'none' or 'audio_vae_fp32' in catalog, 'rocm_audio_vae', '有声视频需要 FP32 音频 VAE。')
    ffmpeg = app_attr("find_tool", _find_tool)('ffmpeg')
    require(ffmpeg, 'rocm_video_ffmpeg', '请安装包含 libx264 与 AAC 的 FFmpeg。')
    def spec(item):
        return str(item.get('abs_path') or item.get('matched_file') or item.get('filename') or 'auto')
    cmd = [str(_tela_exe()),'render',*app_attr("_device_cli_flags", _device_cli_flags)(doc,cfg)]
    if models:
        cmd += ['--models', models]
    cmd += ['--checkpoint',spec(dit),'--text-encoder',spec(te),'--video-vae',spec(catalog.get('video_vae_int8',{}))]
    if audio == 'generate':
        cmd += ['--audio-vae',spec(catalog.get('audio_vae_fp32',{}))]
    if preset:
        cmd += ['--video-preset',preset]
    schedule = ['--knots', PIKA_6STEP_KNOTS if pika else CZX_15STEP_KNOTS] if pika or czx else ['--steps', str(steps)]
    cmd += ['--size',size,'--frames',str(frames),'--audio',audio,'--sampler',sampler,*schedule,
            '--shift',shift,'--cfg',f'{req.cfg:g}','--seed',str(req.seed),'--crf',str(req.crf),'--pix-fmt',req.pix_fmt,
            '--ffmpeg',str(ffmpeg or 'ffmpeg'),'--prompt',prompt]
    if adapter:
        cmd += ['--lora', app_attr("_format_lora_spec", _format_lora_spec)(spec(adapter), req.lora_strength, 'branch', True)]
    if caching:
        cmd += ['--step-cache', cache, '--step-cache-thresh', str(threshold)]
        if taylor:
            cmd += ['--step-cache-alpha', str(alpha)]
    if attention in attention_modes:
        cmd += ['--quant', f'attn={attention}']
    guide_count = sum(_is_video_path(v) for v in req.ref_items)
    if guide_count:
        ffprobe = app_attr("find_tool", _find_tool)('ffprobe')
        require(ffprobe, 'rocm_video_ffprobe', '视频参考需要 ffprobe 读取画幅和方向。')
        cmd += ['--ffprobe', str(ffprobe or 'ffprobe')]
    cmd += visual_flags
    if caps.get('video_preview'):
        cmd += ['--preview', 'on']
    if req.cfg > 1:
        cmd += ['--prompt-neg',negative or '@negative.txt']
    policy = cfg.get('vram_policy','auto')
    mode = cfg.get('vram_budget_mode','recommended')
    budget = ''
    if mode == 'custom' and cfg.get('vram_budget_custom_gb'):
        budget = _format_vram_budget_gb(float(cfg['vram_budget_custom_gb']))
    elif mode == 'low' or policy == 'low_vram':
        budget = compute_vram_budget_presets(float(doc.get('vram_total_gb') or 0))['low_flag']
    if budget:
        cmd += ['--vram-budget',budget]
    cmd += compute_ram_budget_flags(cfg, spill_dir_supported=False)
    cmd += ['-o',output]
    summary = f'ROCm · {workflow} · {frames} 帧 · {padded} 帧采样 · 至少 {rows} 行 · {sampler.upper() if pika else "Euler"} {steps} 步 · {budget or "VRAM auto"}'
    if adapter:
        label = 'Pika Flex v1' if pika else 'LightX2V v1.0'
        summary += f' · {label} × {req.lora_strength:g} (BF16 Branch)'
    if fast:
        summary += ' · ' + {'lightx-fast':'LightX2V Fast', 'czx15-fast':'CZX 15 Fast',
                              'pika-fast':'Pika Flex Fast'}[preset] + ' (experimental)'
    elif czx:
        summary += ' · CZX 15'
    elif req.rocm_lightx_sol:
        summary += ' · CK SOL Tiled · 4096 · ' + ('WMMA BF16' if req.rocm_lora_wmma else 'Vector128') + ' · Wave'
    else:
        if attention in ('ck-int8-tiled','ck-sol-tiled'):
            summary += ' · ' + attention
        if req.rocm_lora_wmma:
            summary += ' · WMMA BF16'
    if req.rocm_vae_ck:
        summary += ' · VAE CK INT8'
    if caching:
        summary += f' · Taylor {threshold:g} α={alpha:g}' if taylor else f' · TeaCache {threshold:g}'
    eff = dict(checkpoint=dit.get('filename','auto'),ckpt_role=dit.get('role',''),ckpt_precision='int4',
               attn_quant=attention if attention != 'auto' else caps.get('video_attention_default', 'bf16'),
               rocm_video_preset=preset,rocm_lightx_sol=req.rocm_lightx_sol,rocm_vae_ck=req.rocm_vae_ck,rocm_lora_wmma=req.rocm_lora_wmma,
               step_cache_alpha=alpha if taylor else None,
               lora=adapter.get('filename','none'),lora_strength=req.lora_strength if adapter else None,
               lora_mode='branch' if adapter else 'none',step_cache=cache,step_cache_thresh=threshold,
               video_submode=req.video_submode,rocm_workflow=workflow,visual_inputs=len(visual_flags)//2,reference_videos=guide_count,
               size=size,frames=frames,padded_frames=padded,steps=steps,sampler=sampler,
               knots=PIKA_6STEP_KNOTS if pika else CZX_15STEP_KNOTS if czx else '',
               audio_arg=audio,cfg=req.cfg,shift=shift,use_window=False,vram_budget=budget,
               gpu_device=doc.get('gpu_device',0),gpu_count=doc.get('gpu_count',1))
    return dict(ok=not conflicts, cmd=cmd,cmd_display=_format_cmd_display(cmd),effective=eff,
                vram_plan={'summary':summary,'level':'err' if conflicts else 'ok','vram_budget':budget},
                conflicts=conflicts,model_conflicts=[],has_errors=bool(conflicts),has_hard_errors=bool(conflicts),has_warnings=False)



def _rocm_image_dits(scan: dict[str, Any], caps: dict[str, Any]) -> list[dict[str, Any]]:
    return [d for q in _rocm_image_formats(caps) for d in scan.get("available_dit", [])
            if d.get("role") == "image" and d.get("precision") == q and d.get("compatible", True)]


def _rocm_swap_engine_spec(engine: str) -> dict[str, Any] | None:
    return ROCM_SWAP_ENGINE_SPECS.get((engine or "").strip().lower())


def _rocm_swap_declared_engines(caps: dict[str, Any]) -> list[str]:
    if caps.get("swap") is not True or caps.get("swap_cli") != ROCM_SWAP_CLI:
        return []
    engines = caps.get("swap_engines")
    if not isinstance(engines, list):
        return []
    return [e for e in ROCM_SWAP_ENGINE_ORDER if e in engines]


def _rocm_swap_attention_modes(caps: dict[str, Any]) -> list[str]:
    advertised = caps.get("swap_attention")
    if not isinstance(advertised, list):
        return []
    return [v for v in advertised if isinstance(v, str) and v in ROCM_SWAP_SUPPORTED_ATTENTION]


def _rocm_swap_checkpoint_record(scan: dict[str, Any], engine: str = "viggle_swap") -> dict[str, Any] | None:
    """Return the installed INT4 checkpoint for one ROCm swap mode."""
    spec = _rocm_swap_engine_spec(engine)
    if not spec:
        return None
    names = {n.lower() for n in spec["checkpoints"]}
    for d in scan.get("available_dit", []) or []:
        name = Path(str(d.get("filename") or "").replace("\\", "/")).name.lower()
        if (name in names and d.get("role") == spec["role"]
                and d.get("precision") == "int4" and d.get("compatible", True)):
            return d
    return None


def _rocm_swap_pika_record(scan: dict[str, Any]) -> dict[str, Any] | None:
    """Return the installed Pika Flex Ref2VA 6-step v1 BF16 LoRA record.

    Ref2VA classic swap has no 25-step fallback: it requires this exact
    adapter file as a separate model path.
    """
    items = _rocm_pika_files(scan)
    if items:
        return items[0]
    for item in scan.get("available_loras", []) or []:
        name = Path(str(item.get("filename") or "").replace("\\", "/")).name.lower()
        if name == _ROCM_PIKA_NAME.lower() and item.get("role") in (None, "", "auto", "ref2va"):
            return item
    for entry in scan.get("catalog", []) or []:
        if entry.get("id") == "lora_pika_ref2va_6step" and entry.get("installed"):
            return {
                "filename": entry.get("matched_file") or entry.get("filename") or _ROCM_PIKA_NAME,
                "abs_path": entry.get("abs_path") or "",
                "role": "ref2va",
            }
    return None


def _rocm_swap_catalog_spec(scan: dict[str, Any], cid: str) -> tuple[dict[str, Any], str]:
    entry = next((c for c in scan.get("catalog", []) or [] if c.get("id") == cid), {}) or {}
    fallback = next((c.get("filename", "") for c in MODEL_CATALOG if c.get("id") == cid), "")
    spec = str(entry.get("abs_path") or entry.get("matched_file") or entry.get("filename") or fallback or "auto")
    return entry, spec


def _resolve_rocm_tokenizer(models_dir: str, scan: dict[str, Any],
                            extra_roots: list[Path] | None = None) -> str:
    """Resolve the Qwen2.5 BPE tokenizer directory (vocab.json + merges.txt)."""
    scanned = str(scan.get("qwen_tokenizer_dir") or "").strip()
    if scanned:
        return scanned
    candidates: list[Path] = []
    env_tok = os.environ.get("TELA_TOKENIZER", "").strip()
    if env_tok:
        candidates.append(Path(env_tok))
    roots: list[Path] = []
    if models_dir:
        roots.append(Path(models_dir))
    for ep in extra_roots or []:
        try:
            roots.append(Path(ep))
        except (TypeError, ValueError):
            continue
    for root in roots:
        candidates.extend([
            root / "text_encoders" / "qwen25_tokenizer",
            root.parent / "comfy" / "text_encoders" / "qwen25_tokenizer",
        ])
    for tok_dir in candidates:
        try:
            if (tok_dir / "vocab.json").is_file() and (tok_dir / "merges.txt").is_file():
                return str(tok_dir)
        except OSError:
            continue
    return ""


def _rocm_image_status(scan: dict[str, Any], caps: dict[str, Any], *, gpu_arch: str = "") -> None:
    # Keep the complete inventory visible, including files for other engines.
    # Only a supported image DiT, INT8 Qwen and the 2D VAE determine readiness.
    dits = _rocm_image_dits(scan, caps)
    text = any(te.get("precision") == "int8" for te in scan.get("available_text_encoders", []))
    scan["core_ready"] = text and bool(scan.get("available_image_vaes"))
    scan["has_h3_image_dit"] = bool(dits)
    scan["ready_for_image"] = scan["core_ready"] and bool(dits)
    if caps.get("video") and caps.get("text_to_video"):
        scan['rocm_pika'] = [item['filename'] for item in _rocm_pika_files(scan)] if caps.get('video_pika_ref2va_6step') else []
        scan['rocm_lightx2v'] = [item['filename'] for item in _rocm_lightx2v_files(scan)] if caps.get('video_lightx2v_fl2va_8step') else []
        scan["ready_for_video"] = bool(text and _rocm_video_dits(scan) and any(
            c.get("id") == "video_vae_int8" and c.get("installed") for c in scan.get("catalog", [])))
    # ROCm Video Swap: open each mode only when doctor declares it and its
    # own model stack is installed. Legacy Swap-only engines keep working.
    installed = {c.get("id") for c in scan.get("catalog", []) or [] if c.get("installed")}
    declared = _rocm_swap_declared_engines(caps)
    attn_modes = _rocm_swap_attention_modes(caps)
    swap_device = (not gpu_arch) or str(gpu_arch).split(":")[0] == "gfx1100"
    common_missing: list[str] = []
    if caps.get("swap") is not True:
        common_missing.append("capabilities.swap")
    if caps.get("swap_cli") != ROCM_SWAP_CLI:
        common_missing.append("swap_cli")
    if not attn_modes:
        common_missing.append("swap_attention")
    if not swap_device:
        common_missing.append("gfx1100")
    for req_id, token in (("video_vae_int8", "video_vae_int8"), ("audio_vae_fp32", "audio_vae_fp32")):
        if req_id not in installed:
            common_missing.append(token)
    if not any(te.get("precision") == "int8" for te in scan.get("available_text_encoders", [])):
        common_missing.append("text_encoder")
    if not scan.get("qwen_tokenizer_dir"):
        common_missing.append("qwen_tokenizer")
    swap_status: dict[str, dict[str, Any]] = {}
    ready_engines: list[str] = []
    for engine in ROCM_SWAP_ENGINE_ORDER:
        spec = ROCM_SWAP_ENGINE_SPECS[engine]
        missing = list(common_missing)
        if engine not in declared:
            missing.append("swap_engines:" + engine)
        if _rocm_swap_checkpoint_record(scan, engine) is None:
            missing.append("checkpoint:" + spec["checkpoints"][0])
        if spec.get("pika_lora") and _rocm_swap_pika_record(scan) is None:
            missing.append("lora:" + _ROCM_PIKA_NAME)
        ready = not missing
        swap_status[engine] = {
            "declared": engine in declared,
            "ready": ready,
            "missing": missing,
        }
        if ready:
            ready_engines.append(engine)
    scan["swap_declared_engines"] = declared
    scan["swap_ready_engines"] = ready_engines
    scan["swap_engine_status"] = swap_status
    scan["ready_for_swap"] = bool(ready_engines)
    vu = _rocm_video_upscale_capability({"capabilities": caps})
    up_scales = _rocm_upscale_capability_scales(vu) if vu else []
    ready_scales = [
        scale for scale in (2, 4)
        if vu is not None and scale in up_scales
        and _rocm_relayvsr_checkpoint(scan, scale) is not None
        and _rocm_relayvsr_vae(scan, scale) is not None
    ]
    scan["rocm_upscale_supported_scales"] = up_scales
    scan["rocm_upscale_ready_scales"] = ready_scales
    scan["ready_for_upscale"] = bool(ready_scales)
    for mode in ("video", "swap"):
        scan["ready_for_" + mode] = bool(caps.get(mode) and scan.get("ready_for_" + mode))


def _rocm_swap_duration_seconds(meta: dict[str, Any] | None) -> float:
    if not meta:
        return 0.0
    try:
        dur = float(meta.get("duration") or 0.0)
    except (TypeError, ValueError):
        dur = 0.0
    if math.isfinite(dur) and dur > 0:
        return dur
    try:
        nb = int(meta.get("nb_frames") or 0)
    except (TypeError, ValueError):
        nb = 0
    if nb > 0:
        try:
            fps = float(meta.get("fps") or 0.0)
        except (TypeError, ValueError):
            fps = 0.0
        return nb / (fps if math.isfinite(fps) and fps > 0 else 24.0)
    return 0.0


def _rocm_swap_explicit_frames(req: "SwapGenReq") -> int | None:
    raw = getattr(req, "frames", None)
    if raw in (None, "", 0):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return -1


def _rocm_swap_max_output_frames() -> int:
    """Largest requested N whose 5+17k ceiling still fits the engine grid cap."""
    return ((ROCM_SWAP_MAX_GRID_FRAMES - 5) // 17) * 17 + 5


def _rocm_swap_timing(
    req: "SwapGenReq",
    meta: dict[str, Any] | None = None,
    *,
    fallback_frames: int = ROCM_SWAP_PREVIEW_MAX_FRAMES,
) -> dict[str, Any]:
    """Resolve ROCm swap start, delivered frames N and engine grid G.

    preview_5s follows the original Studio rules (124-frame cap, short sources
    start at 0, tail starts clamp earlier); full takes the whole source from 0.
    An explicit ``frames=N`` overrides the duration-derived count.  The engine
    receives N while the guide is tail-padded to the 5+17k ceiling G.
    """
    mode = (getattr(req, "duration_mode", "preview_5s") or "preview_5s").strip().lower()
    preview = mode != "full"
    logs: list[str] = []
    errors: list[tuple[str, str]] = []
    try:
        start_val = float(getattr(req, "start_sec", 0.0) if getattr(req, "start_sec", 0.0) is not None else 0.0)
    except (TypeError, ValueError):
        start_val = float("nan")
    if not math.isfinite(start_val) or start_val < 0:
        errors.append(("rocm_swap_start", "试片起始秒必须是不小于 0 的数字。"))
        start_val = 0.0
    src_dur = _rocm_swap_duration_seconds(meta)
    avail: int | None = None
    start_s = 0.0
    if preview:
        start_s = max(0.0, start_val)
        if meta is not None and src_dur > 0:
            if src_dur <= 5.5:
                if start_s > 0.0:
                    logs.append(f"原视频总长 {src_dur:.2f}s，已自动从 0.0s 起完整取段（忽略起始秒 {start_s:.1f}s）。")
                start_s = 0.0
            elif start_s + 5.17 > src_dur:
                clamped_s = max(0.0, round(src_dur - 5.20, 2))
                logs.append(f"起始秒 {start_s:.1f}s 剩余时长不足 5 秒，已自动前移至 {clamped_s:.2f}s。")
                start_s = clamped_s
            avail = max(0, int(round((src_dur - start_s) * 24.0)))
        auto_n = min(ROCM_SWAP_PREVIEW_MAX_FRAMES, avail) if avail is not None else ROCM_SWAP_PREVIEW_MAX_FRAMES
    else:
        if meta is not None and src_dur > 0:
            avail = max(0, int(round(src_dur * 24.0)))
        auto_n = avail if avail is not None else max(ROCM_SWAP_MIN_FRAMES, int(fallback_frames or 0))
    explicit = _rocm_swap_explicit_frames(req)
    max_n = _rocm_swap_max_output_frames()
    frames = explicit if explicit is not None else auto_n
    if explicit is not None:
        if explicit < ROCM_SWAP_MIN_FRAMES or explicit > max_n:
            errors.append(("rocm_swap_frames",
                           f"ROCm 换人输出帧数须在 {ROCM_SWAP_MIN_FRAMES}–{max_n} 帧之间（当前 {explicit}）。"))
        elif avail is not None and explicit > avail:
            need = explicit / 24.0
            errors.append(("rocm_swap_guide_duration",
                           f"引导视频可用时长不足：从 {start_s:g}s 起需要 {explicit} 帧（{need:.2f}s），当前约 {src_dur:.2f}s。"))
    else:
        if frames < ROCM_SWAP_MIN_FRAMES:
            if meta is not None:
                need = ROCM_SWAP_MIN_FRAMES / 24.0
                errors.append(("rocm_swap_guide_duration",
                               f"引导视频可用时长不足：从 {start_s:g}s 起需要 {ROCM_SWAP_MIN_FRAMES} 帧（{need:.2f}s），当前约 {src_dur:.2f}s。"))
        elif frames > max_n:
            errors.append(("rocm_swap_frames",
                           f"ROCm 换人输出帧数须在 {ROCM_SWAP_MIN_FRAMES}–{max_n} 帧之间（当前 {frames}）。"))
    eff_frames = frames if ROCM_SWAP_MIN_FRAMES <= frames <= max_n else max(
        ROCM_SWAP_MIN_FRAMES, min(max_n, frames if frames >= ROCM_SWAP_MIN_FRAMES else ROCM_SWAP_MIN_FRAMES))
    grid_frames, pad_frames = _calc_h3_tail_pad_frames(eff_frames)
    if grid_frames > ROCM_SWAP_MAX_GRID_FRAMES:
        errors.append(("rocm_swap_frames",
                       f"ROCm 换人输出帧数须在 {ROCM_SWAP_MIN_FRAMES}–{max_n} 帧之间（当前 {eff_frames}）。"))
    return {
        "preview": preview,
        "duration_mode": "preview_5s" if preview else "full",
        "start_sec": start_s,
        "frames": eff_frames,
        "grid_frames": grid_frames,
        "pad_frames": pad_frames,
        "explicit": explicit is not None,
        "requested_frames": explicit,
        "auto_frames": auto_n,
        "max_frames": max_n,
        "logs": logs,
        "errors": errors,
    }


def _rocm_swap_frames(req: "SwapGenReq", meta: dict[str, Any] | None = None, *,
                      fallback_frames: int = ROCM_SWAP_PREVIEW_MAX_FRAMES) -> int:
    return int(_rocm_swap_timing(req, meta, fallback_frames=fallback_frames)["frames"])


def _compile_rocm_swap(
    req: "SwapGenReq",
    cfg: dict[str, Any],
    doc: dict[str, Any],
    *,
    target_size: str = "",
    clip_dur: float = 0.0,
    final_audio: str = "",
    guide_input_path_str: str = "<guide_video>",
    out_path_str: str = "outputs/swaps/preview.mp4",
    prompt_arg: str = "@prompt.txt",
    neg_prompt_arg: str = "",
    is_preview: bool = False,
) -> dict[str, Any]:
    """Single compiler for ROCm remake-swap routes (`--stage check|render`).

    Modes are opened one by one from doctor `swap_engines` and their own
    installed INT4 checkpoint: Viggle Remake Swap (W02 command line unchanged),
    Ref2VA classic swap, and Viggle Edit (with keyframe `--pins` mapping).
    Each mode keeps the narrow engine CLI contract; CUDA-only options and
    unverified parameters are rejected instead of silently dropped or forced
    onto the Swap six-step recipe.
    """
    conflicts: list[dict[str, Any]] = []

    def require(ok: Any, cid: str, detail: str) -> None:
        if not ok:
            _add_conflict(conflicts, cid=cid, layer="L0", severity="error", hard=True, message=detail)

    caps = doc.get("capabilities") or {}
    require(caps.get("swap") is True, "rocm_swap_missing",
            "当前 ROCm 引擎不支持视频换人，请更新支持 Viggle Remake Swap / remake-swap 的 ROCm 引擎。")
    require(caps.get("swap_cli") == ROCM_SWAP_CLI, "rocm_swap_cli",
            f"当前 ROCm 引擎缺少 {ROCM_SWAP_CLI} 命令支持，请更新 ROCm 引擎。")
    engines = caps.get("swap_engines")
    if not isinstance(engines, list) or not engines:
        require(False, "rocm_swap_engines",
                "当前 ROCm 引擎未提供换人引擎列表（swap_engines），请更新 ROCm 引擎。")
    swap_engine = (req.swap_engine or "ref2va").strip().lower()
    engine_spec = _rocm_swap_engine_spec(swap_engine)
    if isinstance(engines, list) and engines and (engine_spec is None or swap_engine not in engines):
        declared_text = ", ".join(str(e) for e in engines if isinstance(e, str)) or "无"
        if engine_spec is None:
            require(False, "rocm_swap_engine",
                    f"未知的 ROCm 换人引擎：{swap_engine}；已声明：{declared_text}。")
        else:
            require(False, "rocm_swap_engine",
                    f"当前 ROCm 引擎未提供 {engine_spec['label']} 换人引擎（swap_engines={declared_text}），请更新 ROCm 引擎。")
    if engine_spec is None:
        engine_spec = ROCM_SWAP_ENGINE_SPECS["ref2va"]
    require(doc.get("hip_device_ok") is not False, "rocm_device_missing", "未找到所选 HIP 设备。")
    arch = str(doc.get("gpu_arch") or "").split(":")[0]
    require(arch == "gfx1100", "rocm_swap_device",
            f"ROCm 换人仅支持 gfx1100（RX 7900 系列），当前设备：{arch or '未知'}。")

    # Advertised attention modes (gfx1100 contract: bf16/bf16-wmma/int8/ck-int8-tiled).
    attn_modes = _rocm_swap_attention_modes(caps)
    require(bool(attn_modes), "rocm_swap_attention",
            "当前 ROCm 引擎未声明 swap_attention（需要 bf16/bf16-wmma/int8/ck-int8-tiled）。")
    requested_attn = (req.attn_quant or "auto").strip().lower()
    if requested_attn in ("", "auto"):
        attention = "ck-int8-tiled" if "ck-int8-tiled" in attn_modes else (attn_modes[0] if attn_modes else "ck-int8-tiled")
    else:
        attention = requested_attn
        require(attention in attn_modes, "rocm_swap_attention",
                f"当前引擎不支持换人注意力模式 {attention}；可用：{', '.join(attn_modes) or '无'}。")

    # Output size: default 9:16 @ 0.98MP = 736x1312; guide_mp is an internal
    # guidance resolution, never the delivered video size.
    asp_raw = (req.aspect or "").strip().lower()
    mp_raw = (req.mp or "").strip().lower().replace("mp", "")
    explicit_size = (req.size or "").strip()
    if target_size:
        resolved_size = target_size
        if not _parse_custom_size(resolved_size, min_side=256, max_side=2560):
            require(False, "rocm_swap_size", f"输出尺寸无效：{resolved_size}。")
    else:
        if asp_raw == "custom" or mp_raw == "custom":
            resolved_size = _parse_custom_size(explicit_size, min_side=256, max_side=2560)
            require(bool(resolved_size), "rocm_swap_size", "自定义尺寸需填写宽和高（256–2560，32px 对齐）。")
        elif explicit_size and explicit_size.lower() != "auto":
            resolved_size = _parse_custom_size(explicit_size, min_side=256, max_side=2560)
            require(bool(resolved_size), "rocm_swap_size", "自定义尺寸需填写宽和高（256–2560，32px 对齐）。")
        else:
            asp = (req.aspect or "").strip()
            if not asp or asp_raw == "auto":
                asp = "9:16"
            mp = mp_raw or "0.98"
            require(asp in VIDEO_SIZE_MAP["0.98"], "rocm_swap_size", "请选择受支持的输出比例。")
            require(mp in VIDEO_SIZE_MAP, "rocm_swap_size", "请选择受支持的像素档位。")
            resolved_size = resolve_video_size(asp, mp, "")
    if not resolved_size:
        resolved_size = "736x1312"
    tw, th = [int(x) for x in resolved_size.split("x")]
    require(tw % 32 == 0 and th % 32 == 0, "rocm_swap_size", "输出宽高须为 32 的倍数。")

    # Guide megapixels (internal guidance size): auto resolves to 0.28 for 736x1312.
    out_mp = round((tw * th) / 1_000_000.0, 2)
    try:
        guide_mp = app_attr("_resolve_guide_mp", _resolve_guide_mp)(req.guide_mp, req.char_type, is_remake=True,
                                     has_pins=False, output_mp=out_mp)
    except ValueError as exc:
        guide_mp = ""
        require(False, "rocm_swap_guide_mp", str(exc))
    if not guide_mp or not str(guide_mp).replace(".", "", 1).isdigit():
        require(False, "rocm_swap_guide_mp",
                "ROCm 换人需要数值型引导精细度（默认 auto → 0.28，可填 0.05–4.0）；不支持 1:1/full。")
        guide_mp = guide_mp or "0.28"

    # Media inputs: at least one image reference sheet/keyframe plus one audio-bearing guide video.
    role_raw = (req.role_image or "").strip()
    role_placeholder = role_raw in ("", "<role_image>")
    role_msg = ("请上传完整单张角色设定图（ROCm Viggle 换人仅支持单张角色参考图）。"
                if swap_engine == "viggle_swap"
                else ("请上传编辑参考图（Viggle Edit 关键帧图像）。"
                      if swap_engine == "viggle_edit"
                      else "请上传完整角色参考图（Ref2VA 经典换人）。"))
    require(not role_placeholder, "rocm_swap_role", role_msg)
    if not role_placeholder:
        role_p = Path(role_raw)
        require(role_p.is_file(), "rocm_swap_role", f"找不到角色参考图：{role_raw}")
        require(role_p.suffix.lower() in _IMAGE_EXTS, "rocm_swap_role",
                f"角色参考图须为图片文件：{role_p.name}")

    max_refs = max(1, int(engine_spec.get("max_refs") or 1))
    max_extra_refs = max(0, max_refs - 1)
    extra_imgs: list[str] = []
    if engine_spec["allow_extra_refs"]:
        raw_extras = [str(raw_extra or "").strip()
                      for raw_extra in (req.extra_ref_images or [])
                      if str(raw_extra or "").strip()]
        if len(raw_extras) > max_extra_refs:
            require(False, "rocm_swap_ref",
                    f"{engine_spec['label']} 最多支持 {max_refs} 张参考图（当前 {1 + len(raw_extras)} 张）。")
        for raw_path in raw_extras:
            extra_p = Path(raw_path)
            require(extra_p.is_file(), "rocm_swap_ref", f"找不到追加参考图：{raw_path}")
            require(extra_p.suffix.lower() in _IMAGE_EXTS, "rocm_swap_ref",
                    f"追加参考图须为图片文件：{extra_p.name}")
            if len(extra_imgs) < max_extra_refs:
                extra_imgs.append(str(extra_p))

    guide_raw = (req.guide_video or "").strip()
    if (not guide_input_path_str or guide_input_path_str == "<guide_video>") and guide_raw and guide_raw != "<guide_video>":
        guide_path = guide_raw
    else:
        guide_path = (guide_input_path_str or "").strip()
    guide_placeholder = guide_path in ("", "<guide_video>")
    require(not guide_placeholder, "rocm_swap_guide",
            "请上传包含原声的引导视频（MP4/MOV）。")
    guide_meta: dict[str, Any] | None = None
    if not guide_placeholder:
        guide_p = Path(guide_path)
        require(guide_p.is_file(), "rocm_swap_guide", f"找不到引导视频：{guide_path}")
        require(guide_p.suffix.lower() in _VIDEO_EXTS, "rocm_swap_guide",
                f"引导视频须为视频文件：{guide_p.name}")
        if guide_p.is_file() and guide_p.suffix.lower() in _VIDEO_EXTS:
            gm = app_attr("probe_media_file", _probe_media_file)(guide_p)
            require(bool(gm.get("probed")), "rocm_swap_guide",
                    "无法读取引导视频信息，请确认文件完整且 ffprobe 可用。")
            if gm.get("probed"):
                guide_meta = gm
                require(bool(gm.get("has_audio")), "rocm_swap_audio_missing",
                        "ROCm 换人强制保留原声，请选择包含音轨的有声引导视频。")

    fallback_frames = ROCM_SWAP_PREVIEW_MAX_FRAMES
    if (req.duration_mode or "preview_5s").strip().lower() == "full":
        fallback_frames = int(round(clip_dur * 24.0)) if clip_dur and clip_dur > 0 else 360
    timing = _rocm_swap_timing(req, guide_meta, fallback_frames=fallback_frames)
    for cid, detail in timing["errors"]:
        if not any(c.get("id") == cid and c.get("message") == detail for c in conflicts):
            require(False, cid, detail)
    frames = int(timing["frames"])
    grid_frames = int(timing["grid_frames"])

    # Narrow per-mode recipe: reject LoRA, RefMod, blur/upscale/CUDA-only flags.
    audio_mode = (req.audio_mode or "auto").strip().lower()
    if audio_mode not in ("auto", "forced", ""):
        require(False, "rocm_swap_audio_forced",
                "ROCm 换人强制保留原声（audio_mode=auto/forced），不支持静音或 AI 重新配音。")
    else:
        audio_mode = "forced"

    unsupported: list[str] = []
    if (req.lora or "").strip().lower() not in ("", "auto", "none"):
        unsupported.append("LoRA")
    if (req.lora2 or "").strip().lower() not in ("", "none") or req.extra_loras:
        unsupported.append("附加 LoRA")
    if (req.lora_mode or "").strip().lower() not in ("", "auto", "none"):
        unsupported.append("LoRA 注入模式")
    if req.refmods:
        unsupported.append("RefMod")
    if req.extra_ref_images and not engine_spec["allow_extra_refs"]:
        unsupported.append("追加参考图")
    if (req.pins or "").strip() and not engine_spec["allow_pins"]:
        unsupported.append("关键帧锚定")
    if (req.blur_mode or "none").strip().lower() not in ("", "none"):
        unsupported.append("原片柔化")
    if (req.upscaler or "off").strip().lower() not in ("", "off", "none"):
        unsupported.append("像素超分")
    if (req.latent_upscaler or "off").strip().lower() not in ("", "off", "none"):
        unsupported.append("潜空间二采")
    if (req.controlnet or "off").strip().lower() not in ("", "off", "none") or (req.control_media or "").strip():
        unsupported.append("ControlNet")
    if req.dials:
        unsupported.append("Dial")
    if (req.ref_mask or "").strip():
        unsupported.append("参考掩码")
    unsupported_prefix = {
        "viggle_swap": "ROCm Viggle 换人仅支持单张角色图 + 有声引导视频，请关闭：",
        "ref2va": "ROCm Ref2VA 经典换人仅支持角色参考图 + 有声引导视频，请关闭：",
        "viggle_edit": "ROCm Viggle Edit 仅支持编辑关键帧参考图 + 有声原视频，请关闭：",
    }.get(swap_engine, "ROCm 换人请关闭：")
    require(not unsupported, "rocm_swap_unsupported",
            unsupported_prefix + "、".join(unsupported) + "。")

    # Viggle Edit keyframe mapping: --pins aligns one entry per reference
    # image (role image first, then appended keyframes). Release threshold
    # override stays disabled until the engine contract exposes it.
    pins_csv = ""
    if engine_spec["allow_pins"]:
        pins_list, pins_err = app_attr("parse_and_validate_pins", parse_and_validate_pins)(req.pins)
        numeric_pins = [x for x in pins_list if isinstance(x, int)]
        if pins_err:
            require(False, "invalid_pins", pins_err)
        elif pins_list and not numeric_pins:
            require(False, "pins_all_none",
                    "关键帧号不能全部为 none（至少 1 项需为数字帧号），否则没有任何参考图被锚定。")
        elif pins_list:
            ref_count = (0 if role_placeholder else 1) + len(extra_imgs)
            if len(pins_list) != ref_count:
                require(False, "pins_count_mismatch",
                        f"关键帧号 (--pins {','.join(str(x) for x in pins_list)}) 共有 {len(pins_list)} 个，"
                        f"但当前参考图共 {ref_count} 张；每张参考图需对应 1 项帧号或 none。")
            elif numeric_pins and max(numeric_pins) >= frames:
                require(False, "pins_out_of_range",
                        f"关键帧号 {max(numeric_pins)} 超出当前输出帧数（约 {frames} 帧，"
                        f"合法范围 0..{max(0, frames - 1)}）。")
            else:
                pins_csv = ",".join(str(x) for x in pins_list)
        try:
            ku_val = float(req.keyframe_until if req.keyframe_until is not None else 0.9)
        except (TypeError, ValueError):
            ku_val = 0.9
        if not math.isfinite(ku_val) or abs(ku_val - 0.9) > 1e-6:
            require(False, "rocm_swap_keyframe_until",
                    "ROCm 换人的关键帧释放阈值由引擎固定，暂不支持覆盖 --keyframe-until。")
    else:
        try:
            ku_val = float(req.keyframe_until if req.keyframe_until is not None else 0.9)
        except (TypeError, ValueError):
            ku_val = 0.9
        if not math.isfinite(ku_val) or abs(ku_val - 0.9) > 1e-6:
            require(False, "rocm_swap_keyframe_until",
                    "ROCm 换人暂不支持覆盖 --keyframe-until。")

    cuda_bad: list[str] = []
    if int(req.steps or 0) != 0:
        cuda_bad.append("自定义步数 (--steps)")
    if abs(float(req.cfg if req.cfg is not None else 1.0) - 1.0) > 1e-6:
        cuda_bad.append("CFG ≠ 1")
    if (req.prompt_neg or "").strip():
        cuda_bad.append("负向提示词")
    if (req.knots or "").strip() or (req.shift or "").strip():
        cuda_bad.append("自定义 Sigmas/Shift")
    if (req.sampler or "").strip().lower() not in ("", "auto", "euler"):
        cuda_bad.append("自定义采样器")
    if (req.step_cache or "off").strip().lower() not in ("", "off"):
        cuda_bad.append("步间缓存")
    if ((req.spark_mode or "auto").strip().lower() not in ("", "auto", "off")
            or req.spark_tau is not None or req.spark_warmup is not None or req.spark_min_rows is not None):
        cuda_bad.append("Spark 稀疏注意力")
    if ((req.window_mode or "auto").strip().lower() not in ("", "auto", "off")
            or int(req.window_frames or 0) not in (0, 141) or int(req.window_overlap or 0) not in (0, 39)):
        cuda_bad.append("长视频分窗")
    if (req.ref_cache or "off").strip().lower() not in ("", "off") or req.use_codecopsd or (req.ref_tokens or "full").strip().lower() not in ("", "full"):
        cuda_bad.append("参考 Token 裁剪/缓存")
    if (req.dit_quant or "auto").strip().lower() not in ("", "auto", "int4"):
        cuda_bad.append("DiT 精度覆盖")
    if (req.vae_dec_quant or "auto").strip().lower() not in ("", "auto", "int8"):
        cuda_bad.append("VAE 解码精度覆盖")
    if (req.cuda_graph or "auto").strip().lower() not in ("", "auto", "off"):
        cuda_bad.append("CUDA Graph")
    if int(req.crf if req.crf is not None else 16) != 16 or (req.pix_fmt or "yuv420p") != "yuv420p":
        cuda_bad.append("CRF/色彩格式")
    sampling_msg = {
        "viggle_swap": "ROCm 六步 Euler CFG1 强制固定，不支持参数：",
        "ref2va": "ROCm Ref2VA 经典换人使用 Pika Flex 6 步 LCM，不支持参数：",
        "viggle_edit": "ROCm Viggle Edit 使用引擎专用调度，不支持参数：",
    }.get(swap_engine, "ROCm 换人不支持参数：")
    require(not cuda_bad, "rocm_swap_cuda_args",
            sampling_msg + "、".join(cuda_bad) + "。")
    require(not (req.extra_args or "").strip(), "rocm_swap_extra_args",
            "ROCm 换人请使用受支持的表单参数，不支持附加 CLI 参数。")

    # Models and tools: resolve each path explicitly for the child process.
    models_dir = str(cfg.get("models_dir") or "")
    extra_roots = app_attr("_fallback_model_roots", _fallback_model_roots)(cfg, doc)
    scan = app_attr("scan_models_directory", _scan_models_directory)(
        Path(models_dir) if models_dir else None,
        gpu_cc=0,
        extra_roots=extra_roots,
        tela_version=str(doc.get("tela_version") or ""),
    )

    def spec(item: dict[str, Any], fallback: str = "auto") -> str:
        return str(item.get("abs_path") or item.get("matched_file") or item.get("filename") or fallback)

    requested_ckpt = (req.checkpoint or "auto").strip()
    ckpt_record: dict[str, Any] | None = None
    ckpt_names = tuple(engine_spec["checkpoints"])
    want_names = {n.lower() for n in ckpt_names}
    primary_ckpt = ckpt_names[0]
    expected_role = str(engine_spec["role"])
    exact_record = _rocm_swap_checkpoint_record(scan, swap_engine)
    engine_label = str(engine_spec["label"])
    if requested_ckpt.lower() in ("", "auto"):
        ckpt_record = exact_record
        require(bool(ckpt_record), "rocm_swap_checkpoint",
                f"缺少 ROCm {engine_label} INT4 主模型 {primary_ckpt}。")
    else:
        req_norm = requested_ckpt.replace("\\", "/").lower()
        req_base = Path(requested_ckpt.replace("\\", "/")).name.lower()
        if req_base not in want_names:
            require(False, "rocm_swap_checkpoint",
                    f"ROCm {engine_label} 仅支持 {' / '.join(ckpt_names)}（{expected_role} INT4），"
                    f"不支持 {requested_ckpt}。")
        else:
            matches = [d for d in (scan.get("available_dit") or [])
                       if str(d.get("filename") or "").replace("\\", "/").lower() == req_norm
                       or str(d.get("abs_path") or "").replace("\\", "/").lower() == req_norm
                       or Path(str(d.get("filename") or "").replace("\\", "/")).name.lower() in want_names]
            match = next((d for d in matches if d.get("role") == expected_role
                          and d.get("precision") == "int4" and d.get("compatible", True)), None)
            if matches and match is None:
                require(False, "rocm_swap_checkpoint",
                        f"指定主模型 {requested_ckpt} 不是可用的 {expected_role} INT4 权重。")
            ckpt_record = match
            if not ckpt_record and not any(c["id"] == "rocm_swap_checkpoint" for c in conflicts):
                require(False, "rocm_swap_checkpoint",
                        f"找不到 ROCm {engine_label} 主模型 {requested_ckpt}（需要 {primary_ckpt}）。")
    ckpt_spec = spec(ckpt_record or {}, primary_ckpt)
    pika_spec = ""
    if engine_spec.get("pika_lora"):
        pika_record = _rocm_swap_pika_record(scan)
        require(bool(pika_record), "rocm_swap_lora",
                f"缺少 Ref2VA 换人所需的 Pika Flex 6 步 LCM 模型 {_ROCM_PIKA_NAME}，该模式不可用（不会回退到 25 步）。")
        pika_spec = spec(pika_record, _ROCM_PIKA_NAME) if pika_record else ""

    tes = [t for t in (scan.get("available_text_encoders") or []) if t.get("precision") == "int8"]
    official_te = next((t for t in tes
                        if Path(str(t.get("filename") or "").replace("\\", "/")).name.lower() == ROCM_SWAP_TEXT_ENCODER.lower()), None)
    requested_te = (req.text_encoder or "").strip()
    te_record: dict[str, Any] | None = None
    if requested_te.lower() in ("", "auto"):
        te_record = official_te or (tes[0] if tes else None)
    else:
        req_norm = requested_te.replace("\\", "/").lower()
        exact = [t for t in (scan.get("available_text_encoders") or [])
                 if str(t.get("filename") or "").replace("\\", "/").lower() == req_norm
                 or str(t.get("abs_path") or "").replace("\\", "/").lower() == req_norm
                 or Path(str(t.get("filename") or "").replace("\\", "/")).name.lower() == req_norm]
        te_record = next((t for t in exact if t.get("precision") == "int8"), None)
        if exact and te_record is None:
            require(False, "rocm_swap_text", f"文本编码器 {requested_te} 不是 Qwen INT8 ConvRot（precision=int8）。")
    if te_record is None:
        require(False, "rocm_swap_text",
                f"缺少 Qwen3-VL INT8 ConvRot 文本编码器（{ROCM_SWAP_TEXT_ENCODER}）。")
    te_spec = spec(te_record or {}, ROCM_SWAP_TEXT_ENCODER)

    vae_entry, vae_spec = _rocm_swap_catalog_spec(scan, "video_vae_int8")
    require(bool(vae_entry.get("installed")), "rocm_swap_vae",
            "ROCm 换人需要 INT8 ConvRot 视频 VAE（video_vae_int8）。")
    audio_entry, audio_vae_spec = _rocm_swap_catalog_spec(scan, "audio_vae_fp32")
    require(bool(audio_entry.get("installed")), "rocm_swap_audio_vae",
            "ROCm 换人需要 FP32 音频 VAE（audio_vae_fp32）以保留原声。")

    tokenizer = _resolve_rocm_tokenizer(models_dir, scan, extra_roots)
    require(bool(tokenizer), "rocm_swap_tokenizer",
            "缺少 Qwen2.5 tokenizer 目录（需含 vocab.json 与 merges.txt，可放在 models/text_encoders/qwen25_tokenizer 或设置 TELA_TOKENIZER）。")

    ffmpeg = app_attr("find_tool", _find_tool)("ffmpeg")
    ffprobe = app_attr("find_tool", _find_tool)("ffprobe")
    require(bool(ffmpeg), "rocm_swap_ffmpeg", "请安装包含 libx264 与 AAC 的 FFmpeg。")
    require(bool(ffprobe), "rocm_swap_ffprobe", "需要 ffprobe 读取并核对引导/输出视频。")

    # Prompt: actual complete text is passed via @file (UTF-8, paths may contain spaces).
    if swap_engine == "viggle_edit":
        edit_prompt = _unwrap_nested_swap_prompt(req.custom_prompt).strip()
        require(bool(edit_prompt), "rocm_swap_prompt",
                "请输入视频编辑指令。")
    else:
        require(bool((prompt_arg or "").strip()), "rocm_swap_prompt", "请输入实际换人提示词。")

    stage = "check" if is_preview else "render"
    cmd: list[str] = [str(_tela_exe()), ROCM_SWAP_CLI, "--stage", stage, *app_attr("_device_cli_flags", _device_cli_flags)(doc, cfg)]
    if engine_spec["explicit_flag"]:
        cmd += ["--swap-engine", swap_engine]
    if models_dir:
        cmd += ["--models", models_dir]
    cmd += [
        "--checkpoint", ckpt_spec,
        "--text-encoder", te_spec,
        "--video-vae", vae_spec,
        "--audio-vae", audio_vae_spec,
    ]
    if engine_spec.get("pika_lora") and pika_spec:
        cmd += ["--lora", pika_spec]
    if tokenizer:
        cmd += ["--tokenizer", tokenizer]
    ref_paths = [str(role_raw or "<role_image>")] + extra_imgs
    cmd += ["--guide", str(guide_path)]
    for ref_path in ref_paths:
        cmd += ["--ref", ref_path]
    cmd += [
        "--size", resolved_size,
        "--frames", str(frames),
    ]
    if engine_spec.get("fit_exact"):
        cmd += ["--fit", "exact"]
    cmd += [
        "--seed", str(req.seed),
        "--quant", f"attn={attention}",
        "--guide-mp", str(guide_mp),
    ]
    if swap_engine == "viggle_edit" and pins_csv:
        cmd += ["--pins", pins_csv]
    if ffmpeg:
        cmd += ["--ffmpeg", str(ffmpeg)]
    if ffprobe:
        cmd += ["--ffprobe", str(ffprobe)]
    cmd += ["--prompt", prompt_arg, "-o", out_path_str]

    if engine_spec["six_step_swap"]:
        summary = (f"ROCm · Viggle Remake Swap · {frames} 帧 · {resolved_size} · 24 fps · "
                   f"Euler 6 步 · CFG 1 · attn {attention} · guide-mp {guide_mp} · 强制保留原声")
    elif engine_spec.get("pika_lora"):
        summary = (f"ROCm · Ref2VA 经典换人 · {frames} 帧 · {resolved_size} · 24 fps · "
                   f"Pika Flex 6 步 LCM · attn {attention} · guide-mp {guide_mp} · 强制保留原声")
    else:
        workflow_label = "Viggle Remake Edit"
        pins_note = f" · pins {pins_csv}" if pins_csv else ""
        summary = (f"ROCm · {workflow_label} · {frames} 帧 · {resolved_size} · 24 fps · "
                   f"引擎默认调度{pins_note} · attn {attention} · guide-mp {guide_mp} · 强制保留原声")
    eff_attn = attention
    eff_lora = _ROCM_PIKA_NAME if engine_spec.get("pika_lora") else "none"
    eff = {
        "checkpoint": str((ckpt_record or {}).get("filename") or ckpt_spec),
        "ckpt_role": expected_role,
        "ckpt_precision": "int4",
        "lora": eff_lora,
        "lora_family": "pika" if engine_spec.get("pika_lora") else "",
        "extra_loras": [],
        "swap_engine": swap_engine,
        "swap_cli": ROCM_SWAP_CLI,
        "text_encoder": str((te_record or {}).get("filename") or te_spec),
        "video_vae": vae_spec,
        "audio_vae": audio_vae_spec,
        "tokenizer": tokenizer,
        "ffmpeg": str(ffmpeg or "ffmpeg"),
        "ffprobe": str(ffprobe or "ffprobe"),
        "size": resolved_size,
        "stage2_size": resolved_size,
        "final_size": resolved_size,
        "chained_post_upscaler": False,
        "frames": frames,
        "grid_frames": grid_frames,
        "duration": round(frames / 24.0, 3),
        "duration_mode": timing["duration_mode"],
        "start_sec": round(float(timing["start_sec"]), 3),
        "frames_explicit": bool(timing["explicit"]),
        "lora_path": pika_spec if engine_spec.get("pika_lora") else "",
        "cfg": 1.0,
        "steps": 6 if engine_spec.get("pika_lora") else 0,
        "sampler": "lcm" if engine_spec.get("pika_lora") else ("euler" if engine_spec["six_step_swap"] else ""),
        "use_window": False,
        "window_frames": 0,
        "window_overlap": 0,
        "window_blend": "auto",
        "window_rope": "local",
        "audio_mode": audio_mode,
        "audio_arg": "forced",
        "vram_budget": "",
        "guide_mp": str(guide_mp),
        "attn_quant": eff_attn,
        "spark_reblock_reuse": "off",
        "ref_tokens": "full",
        "ref_cache": "off",
        "refmods": [],
        "ref_images": ref_paths,
        "pins": pins_csv if swap_engine == "viggle_edit" else "",
        "keyframe_until": 0.0,
        "upscaler": "",
        "upscaler_family": "",
        "latent_upscaler": "",
        "latent_upscaler_scale": 1.0,
        "controlnet": "",
        "control": "",
        "dials": [],
        "gpu_limit": 0,
        "gpu_device": int(doc.get("gpu_device") or 0),
        "gpu_count": int(doc.get("gpu_count") or 1),
        "rocm_workflow": str(engine_spec["workflow"]),
    }
    return {
        "ok": not conflicts,
        "cmd": cmd,
        "cmd_display": _format_cmd_display(cmd),
        "effective": eff,
        "vram_plan": {"summary": summary, "level": "err" if conflicts else "ok", "vram_budget": ""},
        "timing_logs": timing["logs"],
        "conflicts": conflicts,
        "model_conflicts": [],
        "has_errors": bool(conflicts),
        "has_hard_errors": bool(conflicts),
        "has_warnings": False,
    }
