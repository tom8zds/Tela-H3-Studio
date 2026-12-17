# -*- coding: utf-8 -*-
"""ROCm-specific video, image, and swap compilers plus readiness helpers.

This module contains the AMD ROCm command/status logic extracted from the legacy
monolithic studio/app.py.  It keeps the upstream module DAG intact: it must not
import studio.app or studio.compilers.pipelines.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import re
import subprocess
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
    _build_latent_upscaler_cli_spec,
    _build_mask_cli_spec,
    _format_lora_spec,
    _parse_refmod_entries,
    _resolve_guide_mp,
)
from studio.core.config_store import _fallback_model_roots, _normalize_preview_mode, _normalize_text_quant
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


def _rocm_preview_cli_mode(cfg: dict[str, Any]) -> str:
    """Map the shared preview setting to the ROCm linear-preview CLI contract.

    The ROCm engine currently exposes linear sampling previews only, so every
    enabled mode (auto/linear/taeh3_12/taeh3_24) maps to ``on`` and ``off``
    stays ``off``.  Never emit taeh3 paths or ``:fps=`` modifiers here.
    """
    norm_pm = app_attr("_normalize_preview_mode", _normalize_preview_mode)
    return "off" if norm_pm((cfg or {}).get("preview_mode")) == "off" else "on"


def _rocm_video_dits(scan: dict[str, Any]) -> list[dict[str, Any]]:
    return [d for role in ('fl2va', 'ref2va') for d in scan.get('available_dit', [])
            if d.get('role') == role and d.get('precision') == 'int4' and d.get('rocm_video_int4')]


def _rocm_video_frames(seconds: float) -> int:
    if not math.isfinite(seconds) or not 0.5 <= seconds <= 600:
        raise ValueError('视频时长需为 0.5–600 秒')
    return math.floor(seconds * 24 + 0.5)


def _rocm_video_inputs(req: 'VideoGenReq', caps: dict[str, Any], preview: bool, require,
                       refmods: list[dict[str, Any]] | None = None) -> tuple[str, list[str], str]:
    """Resolve standard I2V, temporal anchors and ordered reference sheets separately."""
    mode = req.video_submode
    single, first, last = (v.strip() for v in (req.ref_image, req.first_frame, req.last_frame))
    has_refmods = bool(refmods) if refmods is not None else bool(getattr(req, 'refmods', None))
    require(mode in ('standard', 'fl2va', 'multiref') and not any((req.canvas_path, req.mask_path,
            req.facefix, req.shots, req.audio_file, req.control_media)),
            'rocm_video_input', '当前 ROCm 视频支持文字、首尾帧、多张参考图片或视觉 RefMod。请移除其他输入。')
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
        require(not (first or last or single) and (bool(req.ref_items) or has_refmods) and len(req.ref_items) - guides <= limit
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
            if has_refmods:
                return 'ref2va', [], 'Ref2VA'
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


_ROCM_VIDEO_EXTEND_CLI = 'render --extend'
_ROCM_VIDEO_EXTEND_EXTS = ('.mp4', '.mov', '.mkv', '.webm', '.avi')
_ROCM_VIDEO_EXTEND_MIN_PREFIX = 5
_ROCM_VIDEO_EXTEND_AT_RE = re.compile(r'-?[0-9]+')


def _rocm_video_extend_frames(seconds: float) -> int:
    """Delivery frame count N for `--extend`; the engine accepts any N >= 2."""
    if not math.isfinite(seconds) or seconds <= 0 or seconds > 600:
        raise ValueError('视频续写时长需大于 0 且不超过 600 秒')
    return math.floor(seconds * 24 + 0.5)


def _rocm_video_extend_grid_frames(frames: int) -> int:
    """Internal sampling grid G = 5 + 17k covering the delivered frame count."""
    n = max(0, int(frames or 0))
    if n <= 5:
        return 5
    return 5 + 17 * ((n - 5 + 16) // 17)


def _rocm_extend_clip_latent_frames(frames: int) -> int:
    """Latent frame count for a `Clip` of K frames (tela-core video_encoder::Clip)."""
    k = max(1, int(frames or 0))
    if k == 1:
        return 1
    return ((k + 16) // 17) * 5 - 3


def _rocm_extend_context_rows(w: int, h: int, frames: int) -> int:
    return (w // 32) * (h // 32) * _rocm_extend_clip_latent_frames(frames)


def _rocm_extend_audio_samples_until(frame: int) -> int:
    """32 kHz mono sample boundary at a 24 fps frame edge (tela-core video_extend)."""
    return (max(0, int(frame)) * 32000 + 12) // 24


def _rocm_video_extend_size(req: 'VideoGenReq') -> tuple[str, int, int]:
    """Resolve the extend target size; returns ('', w, h) when invalid.

    The engine accepts 32-multiple sides from 64 to 4096. Studio presets stay
    untouched; explicit custom sizes are validated instead of clamped.
    """
    size_raw = (req.size or '').strip()
    if size_raw:
        m = re.fullmatch(r'([0-9]{2,5})\s*[x×*]\s*([0-9]{2,5})', size_raw.lower())
        if not m:
            return '', 0, 0
        w, h = int(m.group(1)), int(m.group(2))
    else:
        asp = (req.aspect or '').strip().lower()
        mp = (req.mp or '').strip().lower()
        if asp == 'custom' or mp == 'custom':
            return '', 0, 0
        size = resolve_video_size(req.aspect, req.mp, req.size)
        try:
            w, h = (int(x) for x in size.split('x'))
        except ValueError:
            return '', 0, 0
    if not (64 <= w <= 4096 and 64 <= h <= 4096 and w % 32 == 0 and h % 32 == 0):
        return '', w, h
    return f'{w}x{h}', w, h


def _rocm_video_extend_capability(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return `capabilities.video_extend` only for a declared gfx1100 ROCm contract.

    `default_enabled=false` means the workflow stays opt-in rather than disabled;
    `device_validated` is preserved verbatim and never promoted to true here.
    """
    if not isinstance(doc, dict) or doc.get('backend') != 'rocm':
        return None
    caps = doc.get('capabilities')
    if not isinstance(caps, dict):
        return None
    ve = caps.get('video_extend')
    if not isinstance(ve, dict) or ve.get('supported') is not True:
        return None
    cli = ve.get('cli')
    if cli is not None and cli != _ROCM_VIDEO_EXTEND_CLI:
        return None
    if str(doc.get('gpu_arch') or '').split(':')[0] != 'gfx1100':
        return None
    return ve


def _rocm_video_extend_reason(doc: dict[str, Any] | None) -> str:
    if not isinstance(doc, dict) or doc.get('backend') != 'rocm':
        return '当前不是 ROCm 引擎，无法使用视频续写。'
    caps = doc.get('capabilities') if isinstance(doc.get('capabilities'), dict) else {}
    ve = caps.get('video_extend')
    if not isinstance(ve, dict):
        return '当前 ROCm 引擎未声明视频续写能力（capabilities.video_extend），请更新引擎。'
    if ve.get('supported') is not True:
        return '当前 ROCm 引擎声明视频续写不可用（video_extend.supported 不为 true）。'
    cli = ve.get('cli')
    if cli is not None and cli != _ROCM_VIDEO_EXTEND_CLI:
        return f'当前 ROCm 引擎的 video_extend.cli 不受支持：{cli}。'
    arch = str(doc.get('gpu_arch') or '').split(':')[0]
    if arch != 'gfx1100':
        return f'ROCm 视频续写仅支持 gfx1100，当前设备：{arch or "未知"}。'
    return ''


def _rocm_video_extend_soft_supported(ve: dict[str, Any] | None) -> bool:
    if not isinstance(ve, dict) or ve.get('soft') is not True:
        return False
    rejected = ve.get('rejected_modifiers')
    return not (isinstance(rejected, list) and ':soft' in rejected)


def _rocm_extend_has_video_ext(path: str) -> bool:
    name = str(path or '').replace('\\', '/').rsplit('/', 1)[-1]
    return Path(name).suffix.lower() in _ROCM_VIDEO_EXTEND_EXTS


def _rocm_extend_is_digits(value: str) -> bool:
    return bool(value) and value.isascii() and value.isdigit()


def _rocm_extend_parse_spec(raw: str) -> dict[str, Any]:
    """Mirror tela-core `ExtendSpec::parse` so Studio can round-trip paths safely."""
    if not raw:
        raise ValueError('missing --extend path')
    path = raw
    frames: int | None = None
    at: int | None = None
    no_audio = False
    soft = False
    while ':' in path:
        head, tail = path.rsplit(':', 1)
        if tail == 'soft':
            if soft:
                raise ValueError('duplicate --extend :soft')
            soft = True
            path = head
        elif tail == 'no-audio':
            if no_audio:
                raise ValueError('duplicate --extend :no-audio')
            no_audio = True
            path = head
        elif tail.startswith('at='):
            if at is not None:
                raise ValueError('duplicate --extend :at')
            value = tail[3:]
            if not value:
                raise ValueError('invalid --extend :at=<idx>')
            if not _ROCM_VIDEO_EXTEND_AT_RE.fullmatch(value):
                raise ValueError(f'invalid --extend :at=<idx> value {value!r}')
            at = int(value)
            path = head
        elif _rocm_extend_is_digits(tail):
            if frames is not None:
                raise ValueError('duplicate --extend frame count')
            frames = int(tail)
            path = head
        elif tail.startswith('-') and _rocm_extend_is_digits(tail[1:]):
            raise ValueError('--extend anchor frame count must be non-negative')
        elif tail == '':
            raise ValueError("empty --extend modifier after ':'")
        elif _rocm_extend_has_video_ext(head):
            raise ValueError(f'unsupported --extend modifier :{tail}')
        else:
            break
    path = path.strip()
    if not path:
        raise ValueError('empty --extend path')
    return {'path': path, 'frames': frames or 0, 'at': at,
            'no_audio': no_audio, 'soft': soft}


def _rocm_video_extend_spec(path: str, *, frames: int = 0, at: int | None = None,
                            no_audio: bool = False) -> str:
    spec = path
    if frames > 0:
        spec += f':{frames}'
    if at is not None:
        spec += f':at={int(at)}'
    if no_audio:
        spec += ':no-audio'
    return spec


def _rocm_extend_prefix_frames(meta: dict[str, Any]) -> int:
    nb = int(meta.get('nb_frames') or 0)
    dur = float(meta.get('duration') or 0.0)
    fps = float(meta.get('fps') or 24.0)
    if nb > 0 and abs(fps - 24.0) <= 0.01:
        return nb
    if dur > 0:
        return int(round(dur * 24.0))
    if nb > 0 and fps > 0:
        return int(round(nb / fps * 24.0))
    return 0


def _rocm_extend_probe_streams(ffprobe_bin: str, path: Path) -> dict[str, Any]:
    """Stream timing/audio details used by the extend preflight; empty on failure."""
    out: dict[str, Any] = {}
    if not ffprobe_bin:
        return out
    try:
        proc = subprocess.run(
            [str(ffprobe_bin), '-v', 'error', '-print_format', 'json', '-show_format',
             '-show_streams', str(path)],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=10,
        )
    except Exception:
        return out
    if proc.returncode != 0:
        return out
    try:
        data = json.loads(proc.stdout or '{}')
    except Exception:
        return out
    streams = data.get('streams') if isinstance(data, dict) else None
    if not isinstance(streams, list):
        return out
    video = next((s for s in streams if isinstance(s, dict) and s.get('codec_type') == 'video'), None)
    audio = next((s for s in streams if isinstance(s, dict) and s.get('codec_type') == 'audio'), None)
    fmt = data.get('format') if isinstance(data.get('format'), dict) else {}

    def _num(stream: dict[str, Any] | None, keys: tuple[str, ...]) -> float | None:
        if not isinstance(stream, dict):
            return None
        for key in keys:
            raw = stream.get(key)
            if raw is None or raw == '':
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(val):
                return val
        return None

    if video is not None:
        out['video_start'] = _num(video, ('start_time',))
    if audio is not None:
        out['has_audio'] = True
        out['audio_start'] = _num(audio, ('start_time',))
        out['audio_duration'] = _num(audio, ('duration',))
        if out['audio_duration'] is None:
            out['audio_duration'] = _num(fmt, ('duration',))
        try:
            out['audio_channels'] = int(audio.get('channels'))
        except (TypeError, ValueError):
            pass
        try:
            out['audio_rate'] = int(audio.get('sample_rate'))
        except (TypeError, ValueError):
            pass
    else:
        out['has_audio'] = False
    return out


def _rocm_video_extend_error_plan(conflicts: list[dict[str, Any]], eff: dict[str, Any],
                                  summary: str) -> dict[str, Any]:
    return {
        'ok': False,
        'cmd': [],
        'cmd_display': '',
        'effective': eff,
        'vram_plan': {'summary': summary or 'ROCm · EXTEND', 'level': 'err'},
        'conflicts': conflicts,
        'model_conflicts': [],
        'has_errors': bool(conflicts),
        'has_hard_errors': bool(conflicts),
        'has_warnings': False,
    }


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
_ROCM_SEEDVR2_MODEL = "seedvr2-3b"
_ROCM_SEEDVR2_SCALES = (2,)
_ROCM_SEEDVR2_QUANT_MODES = ("auto", "int8", "bf16")
_ROCM_SEEDVR2_COLOR_FIX_MODES = ("lab", "wavelet", "adain", "off")
_ROCM_SEEDVR2_WEIGHTS = ("int8_convrot", "bf16")
_ROCM_SEEDVR2_ALIASES = ("seedvr2", "seedvr2-3b", "seedvr2_3b")
_ROCM_SEEDVR2_7B_ALIASES = ("seedvr2-7b", "seedvr2_7b", "seedvr2-7b-sharp", "seedvr2_7b_sharp")
_ROCM_SEEDVR2_MODIFIERS = (
    "vae", "quant", "color-fix", "batch", "overlap", "tile", "tile-overlap", "noise", "seed",
)
_ROCM_SEEDVR2_IMAGE_FORMATS = ("png", "jpg", "jpeg", "webp")
_ROCM_SEEDVR2_IMAGE_MODIFIERS = (
    "vae", "quant", "color-fix", "tile", "tile-overlap", "noise", "seed",
)
_ROCM_RELAYVSR_IMAGE_FORMATS = ("png", "jpg", "jpeg", "webp")
_ROCM_RELAYVSR_IMAGE_MODES = (2, 4)
_ROCM_RELAYVSR_IMAGE_MODIFIER_KEYS = ("quant", "detail", "interval", "vae", "seed")
_ROCM_RELAYVSR_IMAGE_MODIFIERS = (
    "x2", "x4", "quant", "detail", "interval", "vae", "seed",
)
_ROCM_SEEDVR2_IMAGE_INPUT_EXTS = (
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif",
    ".ppm", ".pgm", ".pbm", ".avif",
)

_ROCM_DUB_SOURCE_EXTS = (".mp4", ".mov", ".m4v")
_ROCM_DUB_TEXT_ENCODER = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
_ROCM_DUB_WORKFLOW = "Video Dub"
_ROCM_DUB_ALLOWED_ATTENTION = ("bf16", "bf16-wmma", "int8", "ck-int8", "ck-int8-tiled", "ck-sol", "ck-sol-tiled")


def _rocm_video_dub_capability(doc: dict[str, Any]) -> dict[str, Any]:
    """Read the engine's video dub contract without upgrading an unverified device.

    The native gfx1100 engine advertises ``capabilities.video_dub=true`` and
    ``video_dub_device_validated=false`` until a real device run is recorded.
    Legacy engines never report ``video_dub``; non-gfx1100 builds report false.
    """
    caps = doc.get("capabilities") if isinstance(doc, dict) else None
    caps = caps if isinstance(caps, dict) else {}
    arch = str((doc or {}).get("gpu_arch") or "").split(":")[0]
    declared = caps.get("video_dub") is True
    validated = caps.get("video_dub_device_validated") is True
    return {
        "declared": declared,
        "device_validated": validated,
        "gfx1100": arch == "gfx1100",
        "gpu_arch": arch,
        "supported": declared and arch == "gfx1100",
    }


_ROCM_LATENT_UPSCALER_MODES = ("split", "refine", "upscale_only")


def _rocm_latent_upscaler_contract(caps: Any) -> dict[str, Any] | None:
    """Engine contract for ``--latent-upscaler`` (tela capabilities.latent_upscaler)."""
    if not isinstance(caps, dict) or caps.get("latent_upscaler") is not True:
        return None
    declared = caps.get("latent_upscaler_modes")
    if isinstance(declared, list):
        modes: list[str] = []
        for value in declared:
            if isinstance(value, str):
                mode = value.strip().lower()
                if mode in _ROCM_LATENT_UPSCALER_MODES and mode not in modes:
                    modes.append(mode)
    else:
        modes = list(_ROCM_LATENT_UPSCALER_MODES)
    return {
        "declared": True,
        "modes": modes,
        "device_validated": caps.get("latent_upscaler_device_validated") is True,
    }


def _rocm_video_latent_upscaler_capability(doc: dict[str, Any]) -> dict[str, Any] | None:
    caps = doc.get("capabilities") if isinstance(doc, dict) else None
    contract = _rocm_latent_upscaler_contract(caps)
    if contract is None or not contract.get("modes"):
        return None
    return contract


def _rocm_video_latent_upscaler_reason(doc: dict[str, Any]) -> str:
    caps = doc.get("capabilities") if isinstance(doc, dict) else None
    if not isinstance(caps, dict) or caps.get("latent_upscaler") is not True:
        return "当前 ROCm 引擎未声明潜空间二采能力（capabilities.latent_upscaler），请更新引擎。"
    contract = _rocm_latent_upscaler_contract(caps)
    if not contract or not contract["modes"]:
        return "当前 ROCm 引擎未声明可用的潜空间二采模式（latent_upscaler_modes）。"
    return ""


def _rocm_latent_shifted_sigmas(total_steps: int, shift_video: float) -> list[float]:
    """Mirrors the engine's shifted_schedule for the split-sigma upper bound."""
    steps = int(total_steps or 0)
    if steps < 1:
        return []
    min_t, max_t, scale, sh = 0.0, 1.0, 0.5, float(shift_video)
    end_t = (max_t - min_t) * scale / (steps - 1.0 + scale) + min_t
    sigmas = []
    for i in range(steps):
        raw_t = max_t if steps == 1 else max_t + (end_t - max_t) * (i / (steps - 1))
        sigmas.append(ctypes.c_float((sh * raw_t) / (1.0 + (sh - 1.0) * raw_t)).value)
    sigmas.append(0.0)
    return sigmas


def _rocm_round_to_32(value: float) -> int:
    scaled = round(float(value) / 32.0)
    if not (scaled >= 1.0):
        return 32
    return int(scaled) * 32


def _rocm_str_list(raw: Any, default: tuple[str, ...]) -> list[str]:
    if isinstance(raw, list):
        out: list[str] = []
        for value in raw:
            if not isinstance(value, str):
                continue
            item = value.strip().lower()
            if item and item not in out:
                out.append(item)
        if out:
            return out
    return list(default)


def _rocm_seedvr2_contract(vu: dict[str, Any] | None) -> dict[str, Any] | None:
    """SeedVR2 3B standalone video contract declared by the ROCm engine doctor.

    Requires ``video_upscale.seedvr2=true``, ``seedvr2_models`` containing
    ``seedvr2-3b`` and ``seedvr2_scales`` containing ``2``.  Older relay-only
    engines omit these fields or report ``seedvr2=false``.
    """
    if not isinstance(vu, dict) or vu.get("seedvr2") is not True:
        return None
    raw_models = vu.get("seedvr2_models")
    if not isinstance(raw_models, list):
        return None
    models = [str(v).strip().lower() for v in raw_models if isinstance(v, str) and v.strip()]
    if _ROCM_SEEDVR2_MODEL not in models:
        return None
    raw_scales = vu.get("seedvr2_scales")
    scales: list[int] = []
    if isinstance(raw_scales, list):
        for value in raw_scales:
            if isinstance(value, bool):
                continue
            try:
                iv = int(value)
            except (TypeError, ValueError):
                continue
            if iv in _ROCM_SEEDVR2_SCALES and iv not in scales:
                scales.append(iv)
    if 2 not in scales:
        return None
    return {
        "models": models,
        "scales": scales,
        "weights": _rocm_str_list(vu.get("seedvr2_weights"), _ROCM_SEEDVR2_WEIGHTS),
        "quant": _rocm_str_list(vu.get("seedvr2_quant"), _ROCM_SEEDVR2_QUANT_MODES),
        "color_fix": _rocm_str_list(vu.get("seedvr2_color_fix"), _ROCM_SEEDVR2_COLOR_FIX_MODES),
        "device_validated": vu.get("seedvr2_device_validated") is True,
    }


def _rocm_seedvr2_image_contract(vu: dict[str, Any] | None) -> dict[str, Any] | None:
    """SeedVR2 3B still-image contract declared under ``video_upscale``.

    Requires the SeedVR2 3B video contract plus ``seedvr2_image=true``,
    ``seedvr2_image_formats`` (png/jpg/jpeg/webp subset) and
    ``seedvr2_image_modes`` containing x2.  Legacy engines omit
    ``seedvr2_image`` and keep rejecting image inputs.
    """
    if not isinstance(vu, dict) or _rocm_seedvr2_contract(vu) is None:
        return None
    if vu.get("seedvr2_image") is not True:
        return None
    raw_formats = vu.get("seedvr2_image_formats")
    formats: list[str] = []
    if isinstance(raw_formats, list):
        for value in raw_formats:
            if not isinstance(value, str):
                continue
            fmt = value.strip().lower().lstrip(".")
            if fmt in _ROCM_SEEDVR2_IMAGE_FORMATS and fmt not in formats:
                formats.append(fmt)
    if not formats:
        return None
    raw_modes = vu.get("seedvr2_image_modes")
    modes: list[int] = []
    if isinstance(raw_modes, list):
        for value in raw_modes:
            if isinstance(value, bool):
                continue
            if isinstance(value, int) and value in _ROCM_SEEDVR2_SCALES:
                if value not in modes:
                    modes.append(value)
                continue
            if isinstance(value, str):
                token = value.strip().lower()
                if token in ("x2", "2") and 2 not in modes:
                    modes.append(2)
    if 2 not in modes:
        return None
    raw_modifiers = vu.get("seedvr2_image_modifiers")
    modifiers: list[str] = ["x2"]
    if isinstance(raw_modifiers, list):
        for value in raw_modifiers:
            if not isinstance(value, str):
                continue
            mod = value.strip().lower().replace("_", "-")
            if mod == "x2":
                continue
            if mod in _ROCM_SEEDVR2_IMAGE_MODIFIERS and mod not in modifiers:
                modifiers.append(mod)
    else:
        modifiers.extend(_ROCM_SEEDVR2_IMAGE_MODIFIERS)
    return {
        "formats": formats,
        "modes": modes,
        "modifiers": modifiers,
        "device_validated": vu.get("seedvr2_image_device_validated") is True,
        "single_frame": vu.get("seedvr2_image_single_frame") is not False,
        "cli": str(vu.get("seedvr2_image_cli") or ""),
    }


def _rocm_relayvsr_image_contract(vu: dict[str, Any] | None) -> dict[str, Any] | None:
    """RelayVSR still-image contract declared under ``video_upscale``.

    The image-capable engine switches the legacy ``image`` flag to ``true`` and
    additionally declares ``relayvsr_image=true`` plus formats/modes/modifiers.
    Legacy relay-only engines keep ``image=false`` and are rejected with a
    readable conflict.  A declared ``image_supported_models`` list must include
    ``relayvsr``.
    """
    if not isinstance(vu, dict):
        return None
    if vu.get("image") is not True or vu.get("relayvsr_image") is not True:
        return None
    raw_models = vu.get("image_supported_models")
    if isinstance(raw_models, list):
        models = [str(v).strip().lower() for v in raw_models if isinstance(v, str) and v.strip()]
        if _ROCM_UPSCALE_MODEL not in models:
            return None
    raw_formats = vu.get("relayvsr_image_formats")
    formats: list[str] = []
    if isinstance(raw_formats, list):
        for value in raw_formats:
            if not isinstance(value, str):
                continue
            fmt = value.strip().lower().lstrip(".")
            if fmt in _ROCM_RELAYVSR_IMAGE_FORMATS and fmt not in formats:
                formats.append(fmt)
    if not formats:
        return None
    raw_modes = vu.get("relayvsr_image_modes")
    modes: list[int] = []
    if isinstance(raw_modes, list):
        for value in raw_modes:
            if isinstance(value, bool):
                continue
            if isinstance(value, int) and value in _ROCM_RELAYVSR_IMAGE_MODES:
                if value not in modes:
                    modes.append(value)
                continue
            if isinstance(value, str):
                token = value.strip().lower()
                if token in ("x2", "2") and 2 not in modes:
                    modes.append(2)
                elif token in ("x4", "4") and 4 not in modes:
                    modes.append(4)
    if not modes:
        return None
    modes.sort()
    raw_modifiers = vu.get("relayvsr_image_modifiers")
    modifiers: list[str] = []
    if isinstance(raw_modifiers, list):
        for value in raw_modifiers:
            if not isinstance(value, str):
                continue
            mod = value.strip().lower().replace("_", "-")
            if mod in _ROCM_RELAYVSR_IMAGE_MODIFIERS and mod not in modifiers:
                modifiers.append(mod)
        if not modifiers:
            modifiers = list(_ROCM_RELAYVSR_IMAGE_MODIFIERS)
    else:
        modifiers = list(_ROCM_RELAYVSR_IMAGE_MODIFIERS)
    return {
        "formats": formats,
        "modes": modes,
        "modifiers": modifiers,
        "device_validated": vu.get("relayvsr_image_device_validated") is True,
        "single_frame": vu.get("relayvsr_image_single_frame") is not False,
        "no_audio": vu.get("relayvsr_image_no_audio") is not False,
        "cli": str(vu.get("relayvsr_image_cli") or ""),
    }


def _rocm_relayvsr_image_input_ext(path: str) -> str:
    """Return the lower-case supported RelayVSR image extension (no dot)."""
    return _rocm_seedvr2_image_input_ext(path)


def _rocm_relayvsr_image_route_supported(vu: dict[str, Any] | None) -> bool:
    """Whether RelayVSR image requests are executable on this engine contract."""
    if _rocm_relayvsr_image_contract(vu) is None:
        return False
    models = vu.get("models") if isinstance(vu, dict) else None
    if isinstance(models, list) and _ROCM_UPSCALE_MODEL not in models:
        return False
    return True


def _rocm_seedvr2_image_input_ext(path: str) -> str:
    """Return the lower-case image extension (no dot) for an image-like path."""
    raw = str(path or "").strip()
    if not raw:
        return ""
    try:
        suffix = Path(raw).suffix.lower()
    except (OSError, ValueError):
        return ""
    return suffix.lstrip(".") if suffix in _ROCM_SEEDVR2_IMAGE_INPUT_EXTS else ""


def _rocm_relay_upscale_supported(vu: dict[str, Any] | None) -> bool:
    """Whether ``video_upscale`` advertises the standalone RelayVSR route."""
    if not isinstance(vu, dict):
        return False
    seedvr2_flag = vu.get("seedvr2")
    if seedvr2_flag is True:
        if _rocm_seedvr2_contract(vu) is None:
            return False
    elif seedvr2_flag is not False:
        return False
    models = vu.get("models")
    return isinstance(models, list) and _ROCM_UPSCALE_MODEL in models


_ROCM_CHAINED_MODELS = ("relayvsr", "seedvr2-3b")
_ROCM_CHAINED_MODEL_SCALES: dict[str, tuple[int, ...]] = {
    "relayvsr": (2, 4),
    "seedvr2-3b": (2,),
}
_ROCM_CHAINED_ROUTES = ("text_to_video", "fl2va", "ref2va")


def _rocm_video_chained_contract(vu: Any) -> dict[str, Any] | None:
    """Return the engine's chained video upscaling contract.

    Requires ``video_upscale.chained=true`` together with declared
    ``chained_models`` and a ``chained_upscalers`` mapping that includes the
    model and scale.  Only RelayVSR x2/x4 and SeedVR2 3B x2 are supported.
    """
    if not isinstance(vu, dict) or vu.get("chained") is not True:
        return None
    raw_models = vu.get("chained_models")
    raw_ups = vu.get("chained_upscalers")
    if not isinstance(raw_models, list) or not isinstance(raw_ups, dict):
        return None
    declared_models: list[str] = []
    for value in raw_models:
        if isinstance(value, str):
            model = value.strip().lower()
            if model in _ROCM_CHAINED_MODELS and model not in declared_models:
                declared_models.append(model)
    upscalers: dict[str, list[int]] = {}
    for model in _ROCM_CHAINED_MODELS:
        if model not in declared_models:
            continue
        if model == "seedvr2-3b" and vu.get("seedvr2_chained") is False:
            continue
        raw_scales = raw_ups.get(model)
        if not isinstance(raw_scales, list):
            continue
        allowed = _ROCM_CHAINED_MODEL_SCALES[model]
        scales: list[int] = []
        for value in raw_scales:
            if isinstance(value, bool):
                continue
            if isinstance(value, float) and not value.is_integer():
                continue
            try:
                iv = int(value)
            except (TypeError, ValueError):
                continue
            if iv in allowed and iv not in scales:
                scales.append(iv)
        if scales:
            upscalers[model] = sorted(scales)
    if not upscalers:
        return None
    raw_routes = vu.get("chained_routes")
    if isinstance(raw_routes, list):
        routes: list[str] = []
        for value in raw_routes:
            if isinstance(value, str):
                route = value.strip().lower()
                if route in _ROCM_CHAINED_ROUTES and route not in routes:
                    routes.append(route)
    else:
        routes = list(_ROCM_CHAINED_ROUTES)
    return {
        "models": list(upscalers.keys()),
        "upscalers": upscalers,
        "routes": routes,
        "audio": str(vu.get("chained_audio") or ""),
        "intermediate_lossy": vu.get("chained_intermediate_lossy") is True,
        "device_validated": vu.get("chained_device_validated") is True,
        "generation_only_video": vu.get("chained_generation_only_video") is not False,
    }


def _rocm_video_chained_capability(doc: dict[str, Any]) -> dict[str, Any] | None:
    caps = doc.get("capabilities") if isinstance(doc, dict) else None
    if not isinstance(caps, dict):
        return None
    return _rocm_video_chained_contract(caps.get("video_upscale"))


def _rocm_video_chained_reason(doc: dict[str, Any]) -> str:
    caps = doc.get("capabilities") if isinstance(doc, dict) else None
    vu = caps.get("video_upscale") if isinstance(caps, dict) else None
    if not isinstance(vu, dict) or vu.get("chained") is not True:
        return "当前 ROCm 引擎未声明串联像素超分能力（video_upscale.chained），请更新引擎或关闭 --upscaler。"
    if _rocm_video_chained_contract(vu) is None:
        return "当前 ROCm 引擎未声明可用的串联超分模型/倍率（chained_models / chained_upscalers），请更新引擎。"
    return ""


_ROCM_REFMOD_SUPPORTED_ROUTES = ("FL2VA", "Ref2VA")
_ROCM_REFMOD_ROUTE_CANON = {"FL2VA": "FL2VA", "REF2VA": "Ref2VA"}
_ROCM_REFMOD_REJECTED_ROUTES = (
    "audio_refmod", "remake", "inpaint", "extend", "dub", "chained_upscaler",
)


def _rocm_refmod_contract(caps_or_doc: Any) -> dict[str, Any]:
    """Return the engine's visual RefMod capability contract.

    Only engines that explicitly advertise ``capabilities.refmod=true`` with
    ``refmod_visual`` (default true when omitted) are eligible.  Build and
    render are gated independently by ``refmod_build`` / ``refmod_render`` so a
    missing engine capability never silently degrades to a no-op flag.
    """
    if isinstance(caps_or_doc, dict) and isinstance(caps_or_doc.get("capabilities"), dict):
        caps = caps_or_doc["capabilities"]
    elif isinstance(caps_or_doc, dict):
        caps = caps_or_doc
    else:
        caps = {}
    declared = caps.get("refmod") is True
    visual = bool(declared and caps.get("refmod_visual") is not False)
    build = bool(declared and caps.get("refmod_build") is True and visual)
    render = bool(declared and caps.get("refmod_render") is True and visual)
    audio = bool(declared and caps.get("refmod_audio") is True)
    raw_routes = caps.get("refmod_supported_routes")
    routes: list[str] = []
    if isinstance(raw_routes, list):
        for value in raw_routes:
            if isinstance(value, str):
                route = _ROCM_REFMOD_ROUTE_CANON.get(value.strip().upper())
                if route and route not in routes:
                    routes.append(route)
    if not routes:
        routes = list(_ROCM_REFMOD_SUPPORTED_ROUTES)
    raw_rejected = caps.get("refmod_rejected_routes")
    rejected: list[str] = []
    if isinstance(raw_rejected, list):
        for value in raw_rejected:
            if isinstance(value, str) and value.strip():
                item = value.strip().lower()
                if item not in rejected:
                    rejected.append(item)
    if not rejected:
        rejected = list(_ROCM_REFMOD_REJECTED_ROUTES)
    raw_copies = caps.get("refmod_max_copies")
    max_copies = raw_copies if type(raw_copies) is int and 1 <= raw_copies <= 10 else 10
    raw_members = caps.get("refmod_max_bundle_members")
    max_members = raw_members if type(raw_members) is int and 1 <= raw_members <= 256 else 256
    def _str_list(key: str) -> list[str]:
        raw = caps.get(key)
        if not isinstance(raw, list):
            return []
        return [str(x).strip().lower() for x in raw if isinstance(x, str) and x.strip()]
    return {
        "declared": declared,
        "build": build,
        "render": render,
        "visual": visual,
        "audio": audio,
        "formats": _str_list("refmod_formats"),
        "dtypes": _str_list("refmod_dtypes"),
        "max_copies": max_copies,
        "max_bundle_members": max_members,
        "folder": str(caps.get("refmod_folder") or "refmods"),
        "supported_routes": routes,
        "rejected_routes": rejected,
        "build_cli": str(caps.get("refmod_cli") or ""),
        "render_cli": str(caps.get("refmod_render_cli") or ""),
        "device_validated": caps.get("refmod_device_validated") is True,
    }


def _rocm_refmod_capability(doc: dict[str, Any]) -> dict[str, Any] | None:
    contract = _rocm_refmod_contract(doc)
    return contract if contract["render"] else None


def _rocm_refmod_build_capability(doc: dict[str, Any]) -> dict[str, Any] | None:
    contract = _rocm_refmod_contract(doc)
    return contract if contract["build"] else None


def _rocm_refmod_reason(doc: dict[str, Any]) -> str:
    contract = _rocm_refmod_contract(doc)
    if not contract["declared"]:
        return "当前 ROCm 引擎未声明视觉 RefMod 能力（capabilities.refmod），请更新引擎或移除 RefMod。"
    if not contract["visual"]:
        return "当前 ROCm 引擎未声明视觉 RefMod 支持（capabilities.refmod_visual），请更新引擎。"
    if not contract["render"]:
        return "当前 ROCm 引擎未声明视觉 RefMod 渲染能力（capabilities.refmod_render），请更新引擎或移除 RefMod。"
    return ""


def _rocm_refmod_build_reason(doc: dict[str, Any]) -> str:
    contract = _rocm_refmod_contract(doc)
    if not contract["declared"]:
        return "当前 ROCm 引擎未声明视觉 RefMod 能力（capabilities.refmod），请更新引擎。"
    if not contract["visual"]:
        return "当前 ROCm 引擎未声明视觉 RefMod 支持（capabilities.refmod_visual），请更新引擎。"
    if not contract["build"]:
        return "当前 ROCm 引擎未声明视觉 RefMod 构建能力（capabilities.refmod_build），请更新引擎。"
    return ""


def _rocm_video_upscale_capability(doc: dict[str, Any]) -> dict[str, Any] | None:
    """Return the standalone ROCm video upscale capability contract.

    Legacy engines report ``image=false`` (RelayVSR-only, optionally with
    ``seedvr2_image=true`` for SeedVR2 3B still images).  Image-capable engines
    report ``image=true`` together with ``relayvsr_image=true`` and a valid
    ``relayvsr_image_*`` contract (formats + x2/x4 modes); ``image=true``
    without that contract stays rejected like the pre-image engines.  Engines
    with ``seedvr2=true`` must declare the 3B video contract.  Engines that
    also declare chained upscaling remain eligible for standalone upscaling
    only when the chained contract itself is well formed.
    """
    caps = doc.get("capabilities") if isinstance(doc, dict) else None
    if not isinstance(caps, dict):
        return None
    vu = caps.get("video_upscale")
    if not isinstance(vu, dict):
        return None
    if vu.get("available") is not True or vu.get("target") != "video":
        return None
    if vu.get("standalone") is not True:
        return None
    chained_flag = vu.get("chained")
    if chained_flag is True:
        if _rocm_video_chained_contract(vu) is None:
            return None
    elif chained_flag is not False:
        return None
    image_flag = vu.get("image")
    if image_flag is False:
        pass
    elif image_flag is True:
        if _rocm_relayvsr_image_contract(vu) is None:
            # Mixed/new engine with image=true but an incomplete relayvsr_image
            # declaration must not take down a valid SeedVR2 contract.
            if vu.get("seedvr2") is not True or _rocm_seedvr2_contract(vu) is None:
                return None
    else:
        return None
    if vu.get("seedvr2") is True:
        if _rocm_seedvr2_contract(vu) is not None:
            return vu
        return None
    if vu.get("seedvr2") is not False:
        return None
    models = vu.get("models")
    if not isinstance(models, list) or _ROCM_UPSCALE_MODEL not in models:
        return None
    return vu


def _rocm_workflow_supported(caps: dict[str, Any] | None, kind: str) -> bool:
    """Whether the ROCm engine declares the workflow kind (video_upscale for standalone upscale)."""
    caps = caps if isinstance(caps, dict) else {}
    if kind == "upscale":
        return _rocm_video_upscale_capability({"capabilities": caps}) is not None
    if kind == "refmod_render":
        return _rocm_refmod_capability({"capabilities": caps}) is not None
    if kind == "refmod_build":
        return _rocm_refmod_build_capability({"capabilities": caps}) is not None
    return bool(caps.get(kind))


def _rocm_video_inpaint_arch(gpu_arch: Any) -> str:
    return str(gpu_arch or "").strip().split(":")[0].strip().lower()


def _rocm_video_inpaint_supported(caps: Any, gpu_arch: Any) -> bool:
    """The video inpaint contract is advertised only by gfx1100 builds."""
    return isinstance(caps, dict) and caps.get("video_inpaint") is True and _rocm_video_inpaint_arch(gpu_arch) == "gfx1100"


def _rocm_video_inpaint_facefix_supported(caps: Any, gpu_arch: Any) -> bool:
    """FaceFix is a gfx1100 video-inpaint extension advertised by newer engines."""
    return (_rocm_video_inpaint_supported(caps, gpu_arch)
            and isinstance(caps, dict) and caps.get("video_inpaint_facefix") is True)


def _rocm_video_inpaint_facefix_contract(caps: Any) -> dict[str, Any]:
    caps = caps if isinstance(caps, dict) else {}
    raw_mp = caps.get("video_inpaint_facefix_min_mp")
    min_mp = _ROCM_INPAINT_FACEFIX_MIN_MP
    if isinstance(raw_mp, (int, float)) and not isinstance(raw_mp, bool) and math.isfinite(float(raw_mp)) and float(raw_mp) > 0:
        min_mp = float(raw_mp)
    raw_mult = caps.get("video_inpaint_facefix_spatial_multiple")
    multiple = raw_mult if type(raw_mult) is int and raw_mult > 0 else _ROCM_INPAINT_FACEFIX_SPATIAL_MULTIPLE
    return {
        "min_mp": min_mp,
        "spatial_multiple": multiple,
        "explicit_megapixels": caps.get("video_inpaint_facefix_explicit_megapixels") is True,
        "device_validated": caps.get("video_inpaint_facefix_device_validated") is True,
    }


def _rocm_video_inpaint_capability(doc: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(doc, dict):
        return None
    caps = doc.get("capabilities")
    if not _rocm_video_inpaint_supported(caps, doc.get("gpu_arch")):
        return None
    return caps


def _rocm_video_inpaint_reason(doc: dict[str, Any]) -> str:
    raw_caps = doc.get("capabilities") if isinstance(doc, dict) else None
    caps = raw_caps if isinstance(raw_caps, dict) else {}
    if caps.get("video_inpaint") is not True:
        return "当前 ROCm 引擎未声明视频局部重绘能力（capabilities.video_inpaint），请更新 gfx1100 引擎。"
    arch = _rocm_video_inpaint_arch(doc.get("gpu_arch") if isinstance(doc, dict) else "") or "未知"
    return f"视频局部重绘仅支持 gfx1100 ROCm 引擎（当前架构：{arch}）。"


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


def _rocm_match_relay_vae(scan: dict[str, Any], value: str, scale: int) -> dict[str, Any] | None:
    raw_norm = str(value or "").strip().replace("\\", "/")
    raw_low = raw_norm.lower()
    raw_name = Path(raw_norm).name.lower() if raw_norm else ""
    for rec in scan.get("available_upscaler_vaes") or []:
        if not isinstance(rec, dict):
            continue
        if str(rec.get("family") or "").lower() != "relayvsr":
            continue
        key = "upscale_factor" if rec.get("upscale_factor") is not None else "scale_factor"
        if _rocm_upscale_record_scale(rec, key) != int(scale):
            continue
        fn = str(rec.get("filename") or "").replace("\\", "/").lower()
        ap = str(rec.get("abs_path") or "").replace("\\", "/").lower()
        if raw_low and (
            raw_low == fn
            or raw_low == ap
            or raw_name == Path(fn).name
            or (ap and raw_name == Path(ap).name)
        ):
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


def _rocm_split_upscaler_modifiers(raw: str) -> tuple[str, list[str]]:
    """Split `model[:modifier...]` while leaving a Windows drive-letter colon intact."""
    text = str(raw or "").strip()
    if not text:
        return "", []
    offset = 2 if len(text) >= 2 and text[1] == ":" and text[0].isalpha() else 0
    tail = text[offset:]
    if ":" not in tail:
        return text, []
    merged: list[str] = []
    for part in tail.split(":"):
        if merged and re.search(r"=[A-Za-z]$", merged[-1]) and (part.startswith("\\") or part.startswith("/")):
            merged[-1] = merged[-1] + ":" + part
        else:
            merged.append(part)
    if len(merged) == 1:
        return text, []
    return text[:offset] + merged[0], merged[1:]


def _rocm_seedvr2_record_variant(rec: dict[str, Any]) -> str:
    variant = str(rec.get("variant") or "").strip().lower()
    if variant in ("3b", "7b"):
        return variant
    name = str(rec.get("filename") or "").replace("\\", "/").lower()
    if "7b" in name:
        return "7b"
    if "3b" in name or "seedvr2" in name:
        return "3b"
    return ""


def _rocm_match_seedvr2_record(scan: dict[str, Any], raw_base: str) -> dict[str, Any] | None:
    raw_norm = str(raw_base or "").strip().replace("\\", "/")
    raw_low = raw_norm.lower()
    raw_name = Path(raw_norm).name.lower() if raw_norm else ""
    for rec in scan.get("available_upscalers") or []:
        if not isinstance(rec, dict):
            continue
        if str(rec.get("family") or "").lower() != "seedvr2":
            continue
        if rec.get("compatible") is False:
            continue
        fn = str(rec.get("filename") or "").replace("\\", "/").lower()
        ap = str(rec.get("abs_path") or "").replace("\\", "/").lower()
        if raw_low and (
            raw_low == fn
            or raw_low == ap
            or raw_name == Path(fn).name
            or (ap and raw_name == Path(ap).name)
        ):
            return rec
    return None


def _rocm_seedvr2_checkpoint(scan: dict[str, Any], variant: str = "3b") -> dict[str, Any] | None:
    for rec in scan.get("available_upscalers") or []:
        if not isinstance(rec, dict):
            continue
        if str(rec.get("family") or "").lower() != "seedvr2":
            continue
        if rec.get("compatible") is False:
            continue
        if _rocm_seedvr2_record_variant(rec) == variant:
            return rec
    return None


def _rocm_seedvr2_vae(scan: dict[str, Any]) -> dict[str, Any] | None:
    for rec in scan.get("available_upscaler_vaes") or []:
        if not isinstance(rec, dict):
            continue
        if str(rec.get("family") or "").lower() == "seedvr2":
            return rec
    return None


def _rocm_match_seedvr2_vae(scan: dict[str, Any], value: str) -> dict[str, Any] | None:
    raw_norm = str(value or "").strip().replace("\\", "/")
    raw_low = raw_norm.lower()
    raw_name = Path(raw_norm).name.lower() if raw_norm else ""
    for rec in scan.get("available_upscaler_vaes") or []:
        if not isinstance(rec, dict):
            continue
        if str(rec.get("family") or "").lower() != "seedvr2":
            continue
        fn = str(rec.get("filename") or "").replace("\\", "/").lower()
        ap = str(rec.get("abs_path") or "").replace("\\", "/").lower()
        if raw_low and (
            raw_low == fn
            or raw_low == ap
            or raw_name == Path(fn).name
            or (ap and raw_name == Path(ap).name)
        ):
            return rec
    return None


def _rocm_seedvr2_explicit_record(path_value: str) -> dict[str, Any] | None:
    raw = str(path_value or "").strip()
    if not raw:
        return None
    try:
        candidate = Path(raw)
        if not candidate.is_file():
            return None
    except OSError:
        return None
    name = candidate.name.lower()
    variant = "7b" if "7b" in name else "3b"
    if "int8" in name:
        precision = "int8"
        supports_bf16 = False
    else:
        precision = "bf16"
        supports_bf16 = True
    return {
        "filename": candidate.name,
        "abs_path": str(raw).replace("\\", "/"),
        "family": "seedvr2",
        "variant": variant,
        "precision": precision,
        "supports_bf16_optout": supports_bf16,
        "compatible": True,
        "from_fallback": False,
        "folder": "diffusion_models",
        "_explicit_path": True,
    }


def _rocm_seedvr2_asset_token(rec: dict[str, Any], records: list[dict[str, Any]]) -> str:
    if rec.get("_explicit_path"):
        return str(rec.get("abs_path") or rec.get("filename") or "").replace("\\", "/")
    return _rocm_upscale_asset_token(rec, records)


def _rocm_upscale_failure_plan(
    conflicts: list[dict[str, Any]],
    doc: dict[str, Any],
    *,
    family: str = "",
    spec: str = "",
    summary: str = "",
    effective_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message = summary or (conflicts[0]["message"] if conflicts else "ROCm 独立视频超分配置无效。")
    eff: dict[str, Any] = {
        "upscaler": spec,
        "spec": spec,
        "upscaler_family": family,
        "scale": 2.0,
        "gpu_limit": 0,
        "gpu_device": int(doc.get("gpu_device") or 0),
        "gpu_count": int(doc.get("gpu_count") or 1),
    }
    if effective_extra:
        eff.update(effective_extra)
    return {
        "ok": False,
        "cmd": [],
        "cmd_display": "",
        "effective": eff,
        "vram_plan": {"level": "err", "summary": message},
        "conflicts": conflicts,
        "model_conflicts": [],
        "has_errors": True,
        "has_hard_errors": True,
        "has_warnings": False,
    }


def _rocm_seedvr2_int_value(raw: Any) -> tuple[int | None, bool]:
    """Parse an integer request/modifier value without bool/float coercion."""
    if isinstance(raw, bool) or raw is None:
        return None, False
    if isinstance(raw, int):
        return raw, True
    text = str(raw).strip()
    if not text or not re.fullmatch(r"[+-]?\d+", text):
        return None, False
    try:
        return int(text, 10), True
    except ValueError:
        return None, False


def _rocm_seedvr2_float_value(raw: Any) -> tuple[float | None, bool]:
    if isinstance(raw, bool) or raw is None:
        return None, False
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return None, False
    if not math.isfinite(value):
        return None, False
    return value, True


def _rocm_compile_video_chained_upscaler(
    req: 'VideoGenReq',
    vu: dict[str, Any],
    contract: dict[str, Any],
    scan: dict[str, Any],
    route: str,
    *,
    size: str,
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """Build and validate the chained ``--upscaler`` spec for standard video generation.

    Supports RelayVSR x2/x4 and SeedVR2 3B x2 using the same model token and
    modifier grammar as the standalone ROCm compilers.  The spec is emitted as
    one argv token; seed stays on the generation ``--seed`` carrier unless an
    explicit ``:seed=`` modifier overrides the upscaler seed.  All failures are
    reported as standard hard conflicts and never return a spec.
    """
    conflicts: list[dict[str, Any]] = []

    def require(ok: Any, cid: str, detail: str, layer: str = "L0",
                fix_label: str = "", fix_patch: dict[str, Any] | None = None) -> None:
        if not ok:
            _add_conflict(conflicts, cid=cid, layer=layer, severity="error", hard=True,
                          message=detail, fix_label=fix_label, fix_patch=fix_patch)

    raw = str(getattr(req, "upscaler", "off") or "off").strip()
    base_raw, mod_tokens = _rocm_split_upscaler_modifiers(raw)
    base_norm = base_raw.replace("\\", "/")
    base_low = base_raw.strip().lower()
    base_norm_low = base_norm.lower()
    base_name_low = Path(base_norm).name.lower() if base_norm else ""
    seed_probe = _rocm_match_seedvr2_record(scan, base_raw)
    is_seed = bool(
        seed_probe is not None
        or base_low in _ROCM_SEEDVR2_ALIASES
        or base_low in _ROCM_SEEDVR2_7B_ALIASES
        or "seedvr2" in base_norm_low
    )
    family = "seedvr2" if is_seed else "relayvsr"
    model = "seedvr2-3b" if is_seed else "relayvsr"
    label = "SeedVR2 3B" if is_seed else "RelayVSR"
    req_seed_raw = getattr(req, "seed", -1)
    try:
        req_seed = int(req_seed_raw if req_seed_raw is not None else -1)
    except (TypeError, ValueError):
        req_seed = -1
    meta: dict[str, Any] = {
        "upscaler": "",
        "upscaler_spec": "",
        "spec": "",
        "upscaler_family": family,
        "model": model,
        "label": label,
        "chained": True,
        "scale": 2.0,
        "upscaler_scale": 2.0,
        "base_size": size,
        "output_size": "",
        "final_size": "",
        "quant": "int8",
        "detail": 1.0 if not is_seed else None,
        "interval": 15 if not is_seed else None,
        "color_fix": "lab" if is_seed else None,
        "tile": 0 if is_seed else None,
        "vae": "",
        "seed": req_seed,
        "seed_modifier": None,
        "device_validated": False,
        "chained_device_validated": bool(contract.get("device_validated")),
    }

    if is_seed and (base_low in _ROCM_SEEDVR2_7B_ALIASES or "7b" in base_name_low):
        require(
            False,
            "rocm_video_chained_model",
            "ROCm 串联超分仅支持 RelayVSR ×2/×4 与 SeedVR2 3B ×2，不支持 SeedVR2 7B Sharp（seedvr2-7b）；请改用 SeedVR2 3B 或 RelayVSR。",
            fix_label="改用 SeedVR2 3B", fix_patch={"upscaler": "seedvr2-3b", "upscaler_scale": 2.0},
        )
        return "", meta, conflicts

    # Parse `:xN` and `key=value` modifiers using the native grammar.
    mods: dict[str, str] = {}
    mod_scale: int | None = None
    scale_seen = False
    for token in mod_tokens:
        tok = str(token or "").strip()
        if not tok:
            require(False, "rocm_video_chained_modifier", f"{label} --upscaler 修饰符不能为空。",
                    fix_label="移除空修饰符", fix_patch={"upscaler": base_norm})
            continue
        if "=" not in tok:
            if tok[:1].lower() == "x" and len(tok) > 1:
                if scale_seen:
                    require(False, "rocm_video_chained_scale", f"{label} 倍率修饰符重复。",
                            fix_label="移除重复倍率", fix_patch={"upscaler": base_norm})
                    continue
                scale_seen = True
                try:
                    scale_f = float(tok[1:])
                except ValueError:
                    scale_f = float("nan")
                valid_int = (math.isfinite(scale_f)
                             and abs(scale_f - round(scale_f)) < 1e-6)
                scale_int = int(round(scale_f)) if valid_int else None
                if is_seed:
                    if scale_int != 2:
                        require(False, "rocm_video_chained_scale",
                                f"ROCm 串联超分 SeedVR2 3B 仅支持 2× 倍率，当前倍率修饰符：{tok}。",
                                fix_label="设为 2×", fix_patch={"upscaler_scale": 2.0})
                        continue
                elif scale_int not in (2, 4):
                    require(False, "rocm_video_chained_scale",
                            f"ROCm 串联超分 RelayVSR 仅支持 2× 或 4× 倍率，当前倍率修饰符：{tok}。",
                            fix_label="设为 2×", fix_patch={"upscaler_scale": 2.0})
                    continue
                mod_scale = scale_int
                continue
            require(False, "rocm_video_chained_modifier",
                    f"未知的 {label} 串联超分修饰符：{tok}。",
                    fix_label="移除未知修饰符", fix_patch={"upscaler": base_norm})
            continue
        key_raw, value_raw = tok.split("=", 1)
        key = key_raw.strip().lower().replace("_", "-")
        value = value_raw.strip()
        if not key or not value:
            require(False, "rocm_video_chained_modifier",
                    f"{label} 修饰符格式无效：{tok}（键和值不能为空）。",
                    fix_label="修正修饰符", fix_patch={"upscaler": base_norm})
            continue
        if is_seed:
            if key in ("detail", "interval"):
                require(False, "rocm_video_upscale_unsupported_field",
                        f"SeedVR2 3B 不支持 RelayVSR 修饰符 `{key}`；请移除该修饰符。",
                        fix_label="移除该修饰符", fix_patch={"upscaler": base_norm})
                continue
            allowed_keys = ("color-fix", "batch", "overlap", "tile", "tile-overlap", "noise", "quant", "vae", "seed")
        else:
            if key in ("color-fix", "batch", "overlap", "tile", "tile-overlap", "noise"):
                require(False, "rocm_video_upscale_unsupported_field",
                        f"RelayVSR 不支持 SeedVR2 修饰符 `{key}`；请移除该修饰符。",
                        fix_label="移除该修饰符", fix_patch={"upscaler": base_norm})
                continue
            allowed_keys = ("detail", "interval", "quant", "vae", "seed")
        if key not in allowed_keys:
            require(False, "rocm_video_chained_modifier",
                    f"未知的 {label} 修饰符 `{key}={value}`。",
                    fix_label="移除未知修饰符", fix_patch={"upscaler": base_norm})
            continue
        if key in mods:
            require(False, "rocm_video_chained_modifier", f"重复的 {label} 修饰符：{key}。",
                    fix_label="移除重复修饰符", fix_patch={"upscaler": base_norm})
            continue
        mods[key] = value

    records = scan.get("available_upscalers") or []
    ckpt_rec: dict[str, Any] | None = None
    vae_rec: dict[str, Any] | None = None
    want_scale = 2
    ckpt_token = ""
    vae_token = ""
    detail_val: float | None = None
    interval_val: int | None = None
    q_low = "int8"
    cf_val: str | None = None
    tile_val: int | None = None
    batch_val = 0
    overlap_val = 2
    tile_overlap_val = 64
    noise_val = 1.0
    spec_seed: int | None = None

    # Shared and modifier seed: validate the explicit override up front.
    if "seed" in mods:
        seed_mod_val, seed_mod_ok = _rocm_seedvr2_int_value(mods["seed"])
        if not seed_mod_ok or seed_mod_val is None or seed_mod_val < 0 or seed_mod_val > (1 << 64) - 1:
            require(False, "rocm_video_chained_seed",
                    f"串联超分随机种子需为非负整数，当前：{mods['seed']}。",
                    fix_label="移除种子修饰符", fix_patch={"upscaler": base_norm})
        else:
            spec_seed = seed_mod_val
    meta["seed_modifier"] = spec_seed

    if is_seed:
        # SeedVR2 3B x2 model resolution.
        req_scale_raw = getattr(req, "upscaler_scale", 2.0)
        try:
            req_scale_f = float(req_scale_raw if req_scale_raw is not None else 2.0)
        except (TypeError, ValueError):
            req_scale_f = float("nan")
        if not (math.isfinite(req_scale_f) and abs(req_scale_f - 2.0) < 1e-6):
            require(False, "rocm_video_chained_scale",
                    f"ROCm 串联超分 SeedVR2 3B 仅支持 2× 倍率，当前倍率：{req_scale_raw}；不支持 1×/4× 等其他倍率。",
                    fix_label="设为 2×", fix_patch={"upscaler_scale": 2.0})
        want_scale = 2
        alias_3b = base_low in _ROCM_SEEDVR2_ALIASES
        if alias_3b:
            ckpt_rec = _rocm_seedvr2_checkpoint(scan, "3b")
        else:
            if seed_probe is not None and _rocm_seedvr2_record_variant(seed_probe) == "3b":
                ckpt_rec = seed_probe
            if ckpt_rec is None and ("seedvr2" in base_norm_low or "seedvr2" in base_name_low):
                explicit = _rocm_seedvr2_explicit_record(base_raw)
                if explicit is not None and _rocm_seedvr2_record_variant(explicit) == "3b":
                    ckpt_rec = explicit
            if ckpt_rec is None and Path(base_raw).is_file():
                explicit = _rocm_seedvr2_explicit_record(base_raw)
                if explicit is not None and _rocm_seedvr2_record_variant(explicit) == "3b":
                    ckpt_rec = explicit
        if ckpt_rec is None:
            require(False, "upscaler_ckpt_missing",
                    "未检测到 `SeedVR2 3B` 超分模型权重，请在「模型管家」一键下载配套超分包。",
                    layer="L1", fix_label="改用 RelayVSR", fix_patch={"upscaler": "relayvsr", "upscaler_scale": 2.0})
        if ckpt_rec is not None:
            ckpt_token = _rocm_seedvr2_asset_token(ckpt_rec, records)
            raw_token = base_norm
            abs_norm = str(ckpt_rec.get("abs_path") or "").replace("\\", "/")
            if ckpt_rec.get("_explicit_path"):
                ckpt_token = str(ckpt_rec.get("abs_path") or raw_token)
            elif raw_token and (
                raw_token.startswith("/")
                or re.match(r"^[A-Za-z]:/", raw_token)
                or (abs_norm and raw_token.lower() == abs_norm.lower())
            ):
                ckpt_token = raw_token
        else:
            ckpt_token = "seedvr2-3b" if alias_3b else (base_norm or "seedvr2-3b")

        seed_contract = _rocm_seedvr2_contract(vu) or {}
        q_raw = mods.get("quant", getattr(req, "upscaler_quant", "int8"))
        q_low = str(q_raw if q_raw is not None else "int8").strip().lower() or "auto"
        allowed_q = [q for q in seed_contract.get("quant", _ROCM_SEEDVR2_QUANT_MODES)
                     if q in _ROCM_UPSCALE_QUANT_MODES]
        if not allowed_q:
            allowed_q = list(_ROCM_UPSCALE_QUANT_MODES)
        if q_low not in _ROCM_UPSCALE_QUANT_MODES or q_low not in allowed_q:
            require(False, "rocm_video_chained_quant",
                    f"当前 ROCm 引擎不支持 SeedVR2 3B 权重精度 {q_low}；可用：{'、'.join(allowed_q)}。",
                    fix_label="切回 INT8", fix_patch={"upscaler_quant": "int8"})
            q_low = "int8"

        if ckpt_rec is not None and q_low == "bf16" and q_low in allowed_q:
            if "bf16" not in seed_contract.get("weights", _ROCM_SEEDVR2_WEIGHTS):
                require(False, "rocm_video_chained_quant",
                        "当前 ROCm 引擎未声明 SeedVR2 BF16 权重支持（seedvr2_weights）。",
                        fix_label="切回 INT8", fix_patch={"upscaler_quant": "int8"})
            precision = str(ckpt_rec.get("precision") or "").lower()
            if precision == "int8" or (precision not in ("bf16", "fp16") and not ckpt_rec.get("supports_bf16_optout")):
                require(False, "upscaler_prequant_no_bf16",
                        "预压制 INT8 超分权重不支持 `:quant=bf16` 回退。",
                        layer="L3", fix_label="切回 INT8", fix_patch={"upscaler_quant": "int8"})

        cf_raw = mods.get("color-fix", getattr(req, "upscaler_color_fix", "lab"))
        cf = str(cf_raw if cf_raw is not None else "lab").strip().lower() or "lab"
        if cf == "none":
            cf = "off"
        allowed_cf = [c for c in seed_contract.get("color_fix", _ROCM_SEEDVR2_COLOR_FIX_MODES)
                      if c in _ROCM_SEEDVR2_COLOR_FIX_MODES]
        if not allowed_cf:
            allowed_cf = list(_ROCM_SEEDVR2_COLOR_FIX_MODES)
        if cf not in _ROCM_SEEDVR2_COLOR_FIX_MODES or cf not in allowed_cf:
            require(False, "rocm_video_chained_color_fix",
                    f"当前 ROCm 引擎不支持 SeedVR2 3B 色彩校正 {cf}；可用：{'、'.join(allowed_cf)}。",
                    fix_label="恢复 lab", fix_patch={"upscaler_color_fix": "lab"})
            cf = "lab"
        cf_val = cf

        tile_raw = mods.get("tile", getattr(req, "upscaler_tile", 0))
        tile_val_int, tile_ok = _rocm_seedvr2_int_value(tile_raw if tile_raw is not None else 0)
        if not tile_ok or tile_val_int is None or (tile_val_int != 0 and (tile_val_int < 64 or tile_val_int % 16 != 0)):
            require(False, "rocm_video_chained_tile",
                    f"SeedVR2 3B 空间分块 tile 必须为 0（自动）或 ≥64 且为 16 的倍数，当前：{tile_raw}。",
                    fix_label="设为自动 (0)", fix_patch={"upscaler_tile": 0})
            tile_val_int = 0
        tile_val = tile_val_int

        for mod_key, validator, cid, detail, default_val, fix_key, fix_val in (
            ("batch", lambda v: (v == 0 or (v >= 1 and (v - 1) % 4 == 0)),
             "rocm_video_chained_batch", "SeedVR2 3B 时序 batch 必须为 0（自动）或 4n+1（1、5、9…）", 0, "upscaler_tile", 0),
            ("overlap", lambda v: v >= 0,
             "rocm_video_chained_overlap", "SeedVR2 3B 潜空间重叠帧 overlap 必须为不小于 0 的整数", 2, "upscaler_tile", 0),
            ("tile-overlap", lambda v: v >= 0 and v % 8 == 0,
             "rocm_video_chained_tile_overlap", "SeedVR2 3B 分块重叠 tile-overlap 必须为 ≥0 且为 8 的倍数", 64, "upscaler_tile", 0),
        ):
            if mod_key not in mods:
                continue
            val_int, val_ok = _rocm_seedvr2_int_value(mods[mod_key])
            if not val_ok or val_int is None or not validator(val_int):
                require(False, cid, f"{detail}，当前：{mods[mod_key]}。", fix_label="恢复默认")
                val_int = default_val
            if mod_key == "batch":
                batch_val = val_int
            elif mod_key == "overlap":
                overlap_val = val_int
            else:
                tile_overlap_val = val_int
        if "noise" in mods:
            noise_val_f, noise_ok = _rocm_seedvr2_float_value(mods["noise"])
            if not noise_ok or noise_val_f is None or not (0.0 <= noise_val_f <= 2.0):
                require(False, "rocm_video_chained_noise",
                        f"SeedVR2 3B 输入注入噪点 noise 需为 0–2 之间的数字，当前：{mods['noise']}。",
                        fix_label="恢复默认 1.0")
            else:
                noise_val = noise_val_f

        # RelayVSR-only request fields must stay at defaults for SeedVR2.
        detail_req = getattr(req, "upscaler_detail", 1.0)
        detail_req_f, detail_req_ok = _rocm_seedvr2_float_value(detail_req if detail_req is not None else 1.0)
        if not detail_req_ok or detail_req_f is None or abs(detail_req_f - 1.0) > 1e-6:
            require(False, "rocm_video_upscale_unsupported_field",
                    f"SeedVR2 3B 不支持 RelayVSR 参数 detail（当前：{detail_req}）；请恢复默认值 1.0。",
                    fix_label="恢复默认", fix_patch={"upscaler_detail": 1.0})
        interval_req = getattr(req, "upscaler_interval", 15)
        interval_req_i, interval_req_ok = _rocm_seedvr2_int_value(interval_req if interval_req is not None else 15)
        if not interval_req_ok or interval_req_i is None or interval_req_i != 15:
            require(False, "rocm_video_upscale_unsupported_field",
                    f"SeedVR2 3B 不支持 RelayVSR 参数 interval（当前：{interval_req}）；请恢复默认值 15。",
                    fix_label="恢复默认", fix_patch={"upscaler_interval": 15})

        if "vae" in mods:
            vae_value = str(mods["vae"]).strip()
            vae_rec = _rocm_match_seedvr2_vae(scan, vae_value)
            if vae_rec is None:
                try:
                    vae_path = Path(vae_value)
                    if vae_path.is_file():
                        vae_rec = {
                            "filename": vae_path.name,
                            "abs_path": str(vae_value).replace("\\", "/"),
                            "family": "seedvr2",
                            "upscale_factor": 2,
                            "from_fallback": True,
                            "_explicit_path": True,
                        }
                except OSError:
                    vae_rec = None
            if vae_rec is not None:
                normalized_vae = vae_value.replace("\\", "/")
                if "/" in normalized_vae or vae_rec.get("_explicit_path"):
                    vae_token = normalized_vae
                else:
                    vae_token = _rocm_seedvr2_asset_token(vae_rec, [])
            if not vae_token:
                require(False, "upscaler_vae_missing",
                        f"指定的 SeedVR2 EMA VAE 不存在或未被识别：{vae_value}；请在「模型管家」补全配套 `SeedVR2 3D EMA VAE`。",
                        layer="L1", fix_label="改用自动匹配 VAE", fix_patch={"upscaler": base_norm})
        else:
            vae_rec = _rocm_seedvr2_vae(scan)
            if ckpt_rec is not None and vae_rec is None:
                require(False, "upscaler_vae_missing",
                        "已检测到超分模型，但缺少配套 `SeedVR2 3D EMA VAE`，请在「模型管家」补全对应 VAE。",
                        layer="L1", fix_label="改用 RelayVSR", fix_patch={"upscaler": "relayvsr", "upscaler_scale": 2.0})
            vae_token = _rocm_seedvr2_asset_token(vae_rec, []) if vae_rec else ""
    else:
        # RelayVSR x2/x4 model resolution.
        alias_fixed: int | None = None
        if base_low in ("relayvsr-x1", "relayvsr_x1"):
            require(False, "rocm_video_chained_scale",
                    "ROCm 串联超分 RelayVSR 不支持 1× 倍率；仅支持 2× 或 4×。",
                    fix_label="改用 2×", fix_patch={"upscaler": "relayvsr", "upscaler_scale": 2.0})
        elif base_low in ("relayvsr-x4", "relayvsr_x4"):
            alias_fixed = 4
        elif base_low in ("relayvsr-x2", "relayvsr_x2"):
            alias_fixed = 2
        is_relay_alias = base_low in ("relayvsr", "relayvsr-x2", "relayvsr_x2", "relayvsr-x4", "relayvsr_x4")
        matched_by_name: dict[str, Any] | None = None
        if not is_relay_alias:
            raw_norm_low = base_norm_low
            raw_name = base_name_low
            for rec in records:
                if not isinstance(rec, dict) or str(rec.get("family") or "").lower() != "relayvsr":
                    continue
                fn = str(rec.get("filename") or "").replace("\\", "/").lower()
                ap = str(rec.get("abs_path") or "").replace("\\", "/").lower()
                if raw_norm_low and (
                    raw_norm_low == fn or raw_norm_low == ap or raw_name == Path(fn).name
                    or (ap and raw_name == Path(ap).name)
                ):
                    matched_by_name = rec
                    break
            if matched_by_name is None:
                path_like = bool(
                    "/" in base_norm or "\\" in base_raw or re.match(r"^[A-Za-z]:", base_raw)
                    or base_low.endswith(".safetensors")
                )
                if path_like:
                    explicit_relay: dict[str, Any] | None = None
                    try:
                        if Path(base_raw).is_file():
                            rname = Path(base_raw).name.lower()
                            rel_scale = 4 if ("x4" in rname or "_4x" in rname) else 2
                            rel_prec = "int8" if "int8" in rname else "bf16"
                            explicit_relay = {
                                "filename": Path(base_raw).name,
                                "abs_path": str(base_raw).replace("\\", "/"),
                                "family": "relayvsr",
                                "variant": f"x{rel_scale}",
                                "scale_factor": rel_scale,
                                "precision": rel_prec,
                                "supports_bf16_optout": rel_prec != "int8",
                                "compatible": True,
                                "from_fallback": False,
                                "folder": "diffusion_models",
                                "_explicit_path": True,
                            }
                    except OSError:
                        explicit_relay = None
                    if explicit_relay is not None:
                        matched_by_name = explicit_relay
                    else:
                        require(False, "upscaler_ckpt_missing",
                                f"未检测到 `RelayVSR` 超分模型权重：{base_raw}，请在「模型管家」下载配套超分包或检查路径。",
                                layer="L1", fix_label="改用 RelayVSR ×2", fix_patch={"upscaler": "relayvsr", "upscaler_scale": 2.0})
                else:
                    require(False, "rocm_video_chained_model",
                            f"不支持的串联超分模型：{raw}；可用：RelayVSR（relayvsr / relayvsr-x4）与 SeedVR2 3B（seedvr2-3b）。",
                            fix_label="改用 RelayVSR", fix_patch={"upscaler": "relayvsr", "upscaler_scale": 2.0})
        req_scale_raw = getattr(req, "upscaler_scale", 2.0)
        try:
            req_scale_f = float(req_scale_raw if req_scale_raw is not None else 2.0)
        except (TypeError, ValueError):
            req_scale_f = float("nan")
        req_scale_ok = (math.isfinite(req_scale_f)
                        and abs(req_scale_f - round(req_scale_f)) < 1e-6
                        and int(round(req_scale_f)) in (2, 4))
        if not req_scale_ok:
            require(False, "rocm_video_chained_scale",
                    f"ROCm 串联超分 RelayVSR 倍率仅支持 2× 或 4×，当前倍率：{req_scale_raw}。",
                    fix_label="设为 2×", fix_patch={"upscaler_scale": 2.0})
            req_scale = 2
        else:
            req_scale = int(round(req_scale_f))
        fixed_scale = alias_fixed
        if matched_by_name is not None:
            fixed_scale = _rocm_upscale_record_scale(matched_by_name, "scale_factor")
        if mod_scale is not None:
            if fixed_scale is not None and fixed_scale != mod_scale:
                require(False, "rocm_video_chained_scale",
                        f"所选 RelayVSR 权重/别名固定为 ×{fixed_scale}，与倍率修饰符 x{mod_scale} 不一致。",
                        fix_label=f"设为 {fixed_scale}×", fix_patch={"upscaler_scale": float(fixed_scale)})
            want_scale = mod_scale
        elif fixed_scale is not None:
            want_scale = fixed_scale
        else:
            want_scale = 4 if req_scale_ok and req_scale == 4 else 2
        if req_scale_ok:
            # An explicit x4 alias/weight may carry the schema's default 2× field value;
            # honor the fixed model scale unless the request names another valid scale.
            req_scale_conflict = (
                fixed_scale is not None and req_scale != fixed_scale
                and not (req_scale == 2 and fixed_scale == 4)
            )
            if req_scale_conflict:
                require(False, "rocm_video_chained_scale",
                        f"RelayVSR ×{fixed_scale} 固定为 {fixed_scale}×，当前请求倍率 {req_scale}×；请将倍率设为 {fixed_scale}×。",
                        fix_label=f"设为 {fixed_scale}×", fix_patch={"upscaler_scale": float(fixed_scale)})
            elif mod_scale is not None and req_scale != mod_scale and not (req_scale == 2 and mod_scale == 4):
                require(False, "rocm_video_chained_scale",
                        f"倍率修饰符 x{mod_scale} 与请求倍率 {req_scale}× 不一致。",
                        fix_label=f"设为 {mod_scale}×", fix_patch={"upscaler_scale": float(mod_scale)})
        if matched_by_name is not None:
            ckpt_rec = matched_by_name
        elif is_relay_alias and base_low not in ("relayvsr-x1", "relayvsr_x1"):
            ckpt_rec = _rocm_relayvsr_checkpoint(scan, want_scale)
            if ckpt_rec is None:
                require(False, "upscaler_ckpt_missing",
                        f"未检测到 `RelayVSR ×{want_scale}` 超分模型权重，请在「模型管家」一键下载配套超分包。",
                        layer="L1", fix_label="改用 RelayVSR ×2", fix_patch={"upscaler": "relayvsr", "upscaler_scale": 2.0})
        if ckpt_rec is not None:
            if "/" in base_norm or "\\" in base_raw:
                ckpt_token = base_norm
            else:
                ckpt_token = _rocm_upscale_asset_token(ckpt_rec, records)
        else:
            ckpt_token = base_norm or "relayvsr"

        allowed_q_raw = vu.get("quant")
        allowed_q = ([str(x).strip().lower() for x in allowed_q_raw if isinstance(x, str)]
                     if isinstance(allowed_q_raw, list) and allowed_q_raw else list(_ROCM_UPSCALE_QUANT_MODES))
        q_raw = mods.get("quant", getattr(req, "upscaler_quant", "int8"))
        q_low = str(q_raw if q_raw is not None else "int8").strip().lower() or "auto"
        if q_low not in _ROCM_UPSCALE_QUANT_MODES or q_low not in allowed_q:
            require(False, "rocm_video_chained_quant",
                    f"当前 ROCm 引擎不支持 RelayVSR 权重精度 {q_low}；可用：{'、'.join(allowed_q)}。",
                    fix_label="切回 INT8", fix_patch={"upscaler_quant": "int8"})
            q_low = "int8"
        if ckpt_rec is not None and q_low == "bf16":
            precision = str(ckpt_rec.get("precision") or "").lower()
            if precision == "int8" or (precision not in ("bf16", "fp16") and not ckpt_rec.get("supports_bf16_optout")):
                require(False, "upscaler_prequant_no_bf16",
                        "预压制 INT8 超分权重不支持 `:quant=bf16` 回退。",
                        layer="L3", fix_label="切回 INT8", fix_patch={"upscaler_quant": "int8"})

        detail_raw = mods.get("detail", getattr(req, "upscaler_detail", 1.0) if getattr(req, "upscaler_detail", None) is not None else 1.0)
        detail_f, detail_ok = _rocm_seedvr2_float_value(detail_raw)
        if not detail_ok or detail_f is None or not (0.0 <= detail_f <= 1.0):
            require(False, "rocm_video_chained_detail",
                    f"RelayVSR 细节强化 detail 需为 0–1 之间的数字，当前：{detail_raw}。",
                    fix_label="恢复默认 1.0", fix_patch={"upscaler_detail": 1.0})
            detail_f = 1.0
        detail_val = detail_f
        interval_raw = mods.get("interval", getattr(req, "upscaler_interval", 15) if getattr(req, "upscaler_interval", None) is not None else 15)
        interval_i, interval_ok = _rocm_seedvr2_int_value(interval_raw)
        if not interval_ok or interval_i is None or interval_i < 1:
            require(False, "rocm_video_chained_interval",
                    "RelayVSR 关键帧步距 interval 必须为不小于 1 的整数。",
                    fix_label="恢复默认 15", fix_patch={"upscaler_interval": 15})
            interval_i = 15
        interval_val = interval_i

        unsupported_seedvr2: list[str] = []
        cf_req = getattr(req, "upscaler_color_fix", "lab")
        cf_req_s = str(cf_req if cf_req is not None else "lab").strip().lower() or "lab"
        if cf_req_s not in ("lab",):
            unsupported_seedvr2.append(f"color_fix={cf_req}")
        tile_req_i, tile_req_ok = _rocm_seedvr2_int_value(getattr(req, "upscaler_tile", 0))
        if not tile_req_ok or tile_req_i not in (None, 0):
            unsupported_seedvr2.append(f"tile={getattr(req, 'upscaler_tile', 0)}")
        if unsupported_seedvr2:
            require(False, "rocm_video_upscale_seedvr2",
                    f"ROCm RelayVSR 串联超分不支持 SeedVR2 专用参数：{', '.join(unsupported_seedvr2)}。请恢复默认值。",
                    fix_label="恢复默认", fix_patch={"upscaler_color_fix": "lab", "upscaler_tile": 0})

        if "vae" in mods:
            vae_value = str(mods["vae"]).strip()
            vae_rec = _rocm_match_relay_vae(scan, vae_value, want_scale)
            if vae_rec is None:
                try:
                    vae_path = Path(vae_value)
                    if vae_path.is_file():
                        vae_rec = {
                            "filename": vae_path.name,
                            "abs_path": str(vae_value).replace("\\", "/"),
                            "family": "relayvsr",
                            "upscale_factor": want_scale,
                            "from_fallback": True,
                            "_explicit_path": True,
                        }
                except OSError:
                    vae_rec = None
            if vae_rec is not None:
                normalized_vae = vae_value.replace("\\", "/")
                if "/" in normalized_vae or vae_rec.get("_explicit_path"):
                    vae_token = normalized_vae
                else:
                    vae_token = _rocm_upscale_asset_token(vae_rec, [])
            if not vae_token:
                require(False, "upscaler_vae_missing",
                        f"指定的 RelayVSR ×{want_scale} Flash VAE 不存在或未被识别：{vae_value}；请在「模型管家」补全对应 VAE。",
                        layer="L1", fix_label="改用自动匹配 VAE", fix_patch={"upscaler": base_norm})
        else:
            vae_rec = _rocm_relayvsr_vae(scan, want_scale)
            if ckpt_rec is not None and vae_rec is None:
                require(False, "upscaler_vae_missing",
                        f"已检测到超分模型，但缺少配套 `RelayVSR ×{want_scale} Flash VAE`，请在「模型管家」补全对应 VAE。",
                        layer="L1", fix_label="改用 RelayVSR ×2", fix_patch={"upscaler": "relayvsr", "upscaler_scale": 2.0})
            vae_token = _rocm_upscale_asset_token(vae_rec, []) if vae_rec else ""

    # Capability contract: declared model + scale for chained routes.
    cap_upscalers = contract.get("upscalers") or {}
    if model not in cap_upscalers:
        require(
            False,
            "rocm_video_chained_model",
            f"当前 ROCm 引擎未声明 {label} 串联超分能力（video_upscale.chained_models / chained_upscalers 需包含 {model}）；请更新引擎或改用其他超分模型。",
            fix_label="改用 RelayVSR" if model == "seedvr2-3b" else "改用 SeedVR2 3B",
            fix_patch={"upscaler": "relayvsr" if model == "seedvr2-3b" else "seedvr2-3b", "upscaler_scale": 2.0},
        )
    else:
        cap_scales = cap_upscalers.get(model) or []
        if want_scale not in cap_scales:
            shown = "、".join(str(s) for s in cap_scales) or "无"
            require(False, "rocm_video_chained_scale",
                    f"当前 ROCm 引擎串联超分未声明 {label} ×{want_scale}（可用倍率：{shown}）。",
                    fix_label="改用 2×" if 2 in cap_scales else "关闭像素超分",
                    fix_patch={"upscaler_scale": 2.0} if 2 in cap_scales else {"upscaler": "off"})
    route_key = {"T2V": "text_to_video", "FL2VA": "fl2va", "I2VA": "fl2va", "L2VA": "fl2va",
                 "Ref2VA": "ref2va"}.get(str(route or ""), "")
    routes = list(contract.get("routes") or [])
    if route_key and route_key not in routes:
        require(False, "rocm_video_chained_route",
                f"当前 ROCm 引擎串联超分不支持路线 {route_key}（chained_routes={routes or ['无']}）；仅支持标准 FL2VA / Ref2VA 视频生成。",
                fix_label="关闭像素超分", fix_patch={"upscaler": "off"})

    scale_f = float(want_scale)
    try:
        w_px, h_px = (int(x) for x in str(size).split("x"))
    except (TypeError, ValueError):
        w_px, h_px = 0, 0
    output_size = f"{w_px * want_scale}x{h_px * want_scale}" if w_px > 0 and h_px > 0 else ""
    meta.update({
        "scale": scale_f,
        "upscaler_scale": scale_f,
        "output_size": output_size,
        "final_size": output_size,
        "quant": q_low,
        "detail": detail_val,
        "interval": interval_val,
        "color_fix": cf_val,
        "tile": tile_val,
        "vae": vae_token,
        "seed": req_seed,
        "seed_modifier": spec_seed,
        "device_validated": False,
        "chained_device_validated": bool(contract.get("device_validated")),
    })
    if is_seed:
        meta.update({
            "batch": batch_val,
            "overlap": overlap_val,
            "tile_overlap": tile_overlap_val,
            "noise": noise_val,
        })
    if conflicts:
        return "", meta, conflicts

    parts = [ckpt_token, f"x{want_scale}"]
    if q_low == "bf16":
        parts.append("quant=bf16")
    if is_seed:
        if cf_val and cf_val != "lab":
            parts.append(f"color-fix={cf_val}")
        if batch_val > 0:
            parts.append(f"batch={batch_val}")
        if overlap_val != 2:
            parts.append(f"overlap={overlap_val}")
        if tile_val:
            parts.append(f"tile={tile_val}")
        if "tile-overlap" in mods or tile_overlap_val != 64:
            parts.append(f"tile-overlap={tile_overlap_val}")
        if abs(noise_val - 1.0) > 1e-9:
            parts.append(f"noise={noise_val:g}")
    else:
        if detail_val is not None and abs(detail_val - 1.0) > 1e-3:
            parts.append(f"detail={detail_val:g}")
        if interval_val != 15:
            parts.append(f"interval={interval_val}")
    if vae_token:
        parts.append(f"vae={vae_token}")
    if spec_seed is not None and not (req_seed >= 0 and spec_seed == req_seed):
        parts.append(f"seed={spec_seed}")
    spec = ":".join(parts)
    meta.update({"upscaler": spec, "upscaler_spec": spec, "spec": spec})
    return spec, meta, conflicts


def _compile_rocm_seedvr2_upscale(
    req: 'UpscaleReq',
    cfg: dict[str, Any],
    doc: dict[str, Any],
    vu: dict[str, Any],
    scan: dict[str, Any],
    raw_up: str,
    base_raw: str,
    mod_tokens: list[str],
    conflicts: list[dict[str, Any]],
    *,
    out_path_str: str = "<auto>",
    is_preview: bool = False,
) -> dict[str, Any]:
    """Standalone ROCm SeedVR2 3B video and still-image upscale compiler.

    Video ×2 accepts the SeedVR2 3B checkpoint + EMA VAE; still-image ×2 is
    accepted only when the engine declares ``video_upscale.seedvr2_image=true``
    with matching formats/modes.  7B weights, RelayVSR image requests,
    non-×2 scales, mixed video/image outputs and unsupported modifiers are
    reported as standard hard conflicts and never produce a command.
    """

    def require(ok: Any, cid: str, detail: str, layer: str = "L0",
                fix_label: str = "", fix_patch: dict[str, Any] | None = None) -> None:
        if not ok:
            _add_conflict(conflicts, cid=cid, layer=layer, severity="error", hard=True,
                          message=detail, fix_label=fix_label, fix_patch=fix_patch)

    contract = _rocm_seedvr2_contract(vu)
    if contract is None:
        require(
            False,
            "rocm_video_upscale_engine",
            "当前 ROCm 引擎未声明 SeedVR2 3B 视频超分能力（需要 video_upscale.seedvr2=true、seedvr2_models 含 seedvr2-3b、seedvr2_scales 含 2）；请更新引擎或改用 RelayVSR。",
            fix_label="改用 RelayVSR",
            fix_patch={"upscaler": "relayvsr", "scale": 2.0},
        )
        return _rocm_upscale_failure_plan(conflicts, doc, family="seedvr2")

    in_raw = str(req.input_path or "").strip()
    in_ext_bare = _rocm_seedvr2_image_input_ext(in_raw)
    input_is_image = bool(in_ext_bare) and not _is_video_path(in_raw)
    image_contract = _rocm_seedvr2_image_contract(vu) if input_is_image else None
    target_is_image = bool(input_is_image and image_contract is not None)

    base_low = str(base_raw or "").strip().lower()
    base_norm_low = str(base_raw or "").replace("\\", "/").lower()
    base_name_low = Path(base_norm_low).name if base_norm_low else ""

    # Parse `:x2`, `:quant=...`, `:vae=...` and SeedVR2 modifiers from the upscaler spec.
    mods: dict[str, str] = {}
    scale_mod: float | None = None
    scale_seen = False
    for token in mod_tokens:
        tok = str(token or "").strip()
        if not tok:
            require(False, "rocm_video_upscale_modifier", "SeedVR2 --upscaler 修饰符不能为空。",
                    fix_label="移除空修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")})
            continue
        if "=" not in tok:
            if tok[:1].lower() == "x" and len(tok) > 1:
                if scale_seen:
                    require(False, "rocm_video_upscale_scale", "SeedVR2 倍率修饰符重复。",
                            fix_label="移除重复倍率", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")})
                    continue
                scale_seen = True
                try:
                    scale_mod = float(tok[1:])
                except ValueError:
                    scale_mod = float("nan")
                if not math.isfinite(scale_mod):
                    require(False, "rocm_video_upscale_scale",
                            f"SeedVR2 3B 仅支持 2× 超分倍率，当前倍率修饰符无效：{tok}。",
                            fix_label="设为 2×", fix_patch={"scale": 2.0})
                    scale_mod = None
                continue
            require(
                False,
                "rocm_video_upscale_modifier",
                f"未知的 SeedVR2 修饰符：{tok}；可用：x2、vae=、quant=、color-fix=、batch=、overlap=、tile=、tile-overlap=、noise=、seed=。",
                fix_label="移除未知修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
            )
            continue
        key_raw, value_raw = tok.split("=", 1)
        key = key_raw.strip().lower().replace("_", "-")
        value = value_raw.strip()
        if not key or not value:
            require(False, "rocm_video_upscale_modifier",
                    f"SeedVR2 修饰符格式无效：{tok}（键和值不能为空）。",
                    fix_label="修正修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")})
            continue
        if key in ("detail", "interval"):
            require(
                False,
                "rocm_video_upscale_unsupported_field",
                f"SeedVR2 3B 不支持 RelayVSR 修饰符 `{key}`；请移除该修饰符。",
                fix_label="移除该修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
            )
            continue
        if key not in _ROCM_SEEDVR2_MODIFIERS:
            require(
                False,
                "rocm_video_upscale_modifier",
                f"未知的 SeedVR2 修饰符 `{key}={value}`；可用：x2、vae=、quant=、color-fix=、batch=、overlap=、tile=、tile-overlap=、noise=、seed=。",
                fix_label="移除未知修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
            )
            continue
        if target_is_image and key in ("batch", "overlap"):
            require(
                False,
                "rocm_video_upscale_unsupported_field",
                f"SeedVR2 单帧图像超分不接受时序修饰符 `{key}`；请移除该修饰符（图片仅单帧）。",
                fix_label="移除该修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
            )
            continue
        if target_is_image and key not in image_contract["modifiers"]:
            require(
                False,
                "rocm_video_upscale_modifier",
                f"当前 ROCm 引擎的图像超分不支持修饰符 `{key}`；可用：{'、'.join(image_contract['modifiers'])}。",
                fix_label="移除该修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
            )
            continue
        if key in mods:
            require(False, "rocm_video_upscale_modifier", f"重复的 SeedVR2 修饰符：{key}。",
                    fix_label="移除重复修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")})
            continue
        mods[key] = value

    # Scale: ROCm SeedVR2 3B is ×2 only.
    raw_scale = scale_mod if scale_mod is not None else (req.scale if req.scale is not None else 2.0)
    try:
        scale_float = float(raw_scale)
    except (TypeError, ValueError):
        scale_float = float("nan")
    scale_ok = math.isfinite(scale_float) and abs(scale_float - 2.0) < 1e-6
    if not scale_ok:
        shown_scale = scale_mod if scale_mod is not None else (req.scale if req.scale is not None else 2.0)
        if target_is_image:
            scale_detail = (
                f"ROCm SeedVR2 3B 图像超分仅支持 2× 倍率，当前倍率：{shown_scale}；不支持 1×/4× 等其他倍率。"
            )
        else:
            scale_detail = (
                f"ROCm SeedVR2 3B 独立视频超分仅支持 2× 倍率，当前倍率：{shown_scale}；不支持 1×/4× 等其他倍率。"
            )
        require(
            False,
            "rocm_video_upscale_scale",
            scale_detail,
            fix_label="设为 2×", fix_patch={"scale": 2.0},
        )
    scale_val = 2.0

    # Quantization.
    q_raw = mods.get("quant", req.quant if req.quant is not None else "int8")
    q_low = str(q_raw).strip().lower() or "auto"
    allowed_quant = [q for q in contract["quant"] if q in _ROCM_UPSCALE_QUANT_MODES]
    if not allowed_quant:
        allowed_quant = list(_ROCM_UPSCALE_QUANT_MODES)
    if q_low not in _ROCM_UPSCALE_QUANT_MODES or q_low not in allowed_quant:
        require(
            False,
            "rocm_video_upscale_quant",
            f"当前 ROCm 引擎不支持 SeedVR2 权重精度 {q_low}；可用：{'、'.join(allowed_quant)}。",
            fix_label="切回 INT8", fix_patch={"quant": "int8"},
        )
        q_low = "int8"

    # Color fix.
    cf_raw = mods.get("color-fix", req.color_fix if req.color_fix is not None else "lab")
    cf = str(cf_raw).strip().lower() or "lab"
    if cf == "none":
        cf = "off"
    allowed_cf = [c for c in contract["color_fix"] if c in _ROCM_SEEDVR2_COLOR_FIX_MODES]
    if not allowed_cf:
        allowed_cf = list(_ROCM_SEEDVR2_COLOR_FIX_MODES)
    if cf not in _ROCM_SEEDVR2_COLOR_FIX_MODES or cf not in allowed_cf:
        require(
            False,
            "rocm_video_upscale_color_fix",
            f"当前 ROCm 引擎不支持 SeedVR2 色彩校正 {cf}；可用：{'、'.join(allowed_cf)}。",
            fix_label="恢复 lab", fix_patch={"color_fix": "lab"},
        )
        cf = "lab"

    # Batch (0 = auto or 4n+1); temporal batch is not meaningful for single still frames.
    batch_raw = req.batch_size if req.batch_size is not None else 0
    if target_is_image:
        batch_req, batch_req_ok = _rocm_seedvr2_int_value(batch_raw)
        if not batch_req_ok or batch_req not in (None, 0):
            require(
                False,
                "rocm_video_upscale_batch",
                f"SeedVR2 单帧图像超分不使用时序 batch（当前：{batch_raw}）；请保持默认 0。",
                fix_label="设为自动 (0)", fix_patch={"batch_size": 0},
            )
        batch_val = 0
    else:
        batch_raw = mods.get("batch", req.batch_size if req.batch_size is not None else 0)
        batch_val, batch_ok = _rocm_seedvr2_int_value(batch_raw)
        if not batch_ok or batch_val is None or (batch_val != 0 and (batch_val < 1 or (batch_val - 1) % 4 != 0)):
            require(
                False,
                "rocm_video_upscale_batch",
                f"SeedVR2 时序 batch 必须为 0（自动）或 4n+1（1、5、9、13…），当前：{batch_raw}。",
                fix_label="设为自动 (0)", fix_patch={"batch_size": 0},
            )
            batch_val = 0

    # Temporal latent overlap (>= 0); not meaningful for single still frames.
    overlap_raw = req.overlap if req.overlap is not None else 2
    if target_is_image:
        overlap_req, overlap_req_ok = _rocm_seedvr2_int_value(overlap_raw)
        if not overlap_req_ok or overlap_req not in (None, 2):
            require(
                False,
                "rocm_video_upscale_overlap",
                f"SeedVR2 单帧图像超分不使用时序 overlap（当前：{overlap_raw}）；请保持默认 2。",
                fix_label="恢复默认 2", fix_patch={"overlap": 2},
            )
        overlap_val = 2
    else:
        overlap_raw = mods.get("overlap", req.overlap if req.overlap is not None else 2)
        overlap_val, overlap_ok = _rocm_seedvr2_int_value(overlap_raw)
        if not overlap_ok or overlap_val is None or overlap_val < 0:
            require(
                False,
                "rocm_video_upscale_overlap",
                f"SeedVR2 潜空间重叠帧 overlap 必须为不小于 0 的整数，当前：{overlap_raw}。",
                fix_label="恢复默认 2", fix_patch={"overlap": 2},
            )
            overlap_val = 2

    # Spatial tile (0 = auto or multiple of 16 >= 64).
    tile_raw = mods.get("tile", req.tile if req.tile is not None else 0)
    tile_val, tile_ok = _rocm_seedvr2_int_value(tile_raw)
    if not tile_ok or tile_val is None or (tile_val != 0 and (tile_val < 64 or tile_val % 16 != 0)):
        require(
            False,
            "rocm_video_upscale_tile",
            f"SeedVR2 空域分块 tile 必须为 0（自动）或 ≥64 且为 16 的倍数，当前：{tile_raw}。",
            fix_label="设为自动 (0)", fix_patch={"tile": 0},
        )
        tile_val = 0

    # Tile overlap (multiple of 8 >= 0).
    tile_overlap_raw = mods.get("tile-overlap", req.tile_overlap if req.tile_overlap is not None else 64)
    tile_overlap_val, tile_overlap_ok = _rocm_seedvr2_int_value(tile_overlap_raw)
    if not tile_overlap_ok or tile_overlap_val is None or tile_overlap_val < 0 or tile_overlap_val % 8 != 0:
        require(
            False,
            "rocm_video_upscale_tile_overlap",
            f"SeedVR2 分块重叠 tile-overlap 必须为 ≥0 且为 8 的倍数，当前：{tile_overlap_raw}。",
            fix_label="恢复默认 64", fix_patch={"tile_overlap": 64},
        )
        tile_overlap_val = 64

    # Input noise scale [0, 2].
    noise_raw = mods.get("noise", req.noise if req.noise is not None else 1.0)
    noise_val, noise_ok = _rocm_seedvr2_float_value(noise_raw)
    if not noise_ok or noise_val is None or not (0.0 <= noise_val <= 2.0):
        require(
            False,
            "rocm_video_upscale_noise",
            f"SeedVR2 输入注入噪点 noise 需为 0–2 之间的数字，当前：{noise_raw}。",
            fix_label="恢复默认 1.0", fix_patch={"noise": 1.0},
        )
        noise_val = 1.0

    if target_is_image and image_contract is not None:
        for mod_key, active in (
            ("tile", tile_val != 0),
            ("tile-overlap", tile_val != 0 or tile_overlap_val != 64),
            ("noise", abs(noise_val - 1.0) > 1e-9),
        ):
            if active and mod_key not in image_contract["modifiers"]:
                require(
                    False,
                    "rocm_video_upscale_modifier",
                    f"当前 ROCm 引擎的图像超分不支持修饰符 `{mod_key}`；可用：{'、'.join(image_contract['modifiers'])}。",
                    fix_label="恢复默认",
                )

    # Seed: -1 (random) from request, or non-negative integer (uint64 range).
    if "seed" in mods:
        seed_val, seed_ok = _rocm_seedvr2_int_value(mods["seed"])
        if not seed_ok or seed_val is None or seed_val < 0 or seed_val > (1 << 64) - 1:
            require(
                False,
                "rocm_video_upscale_seed",
                f"SeedVR2 随机种子需为非负整数（0–{((1 << 64) - 1)}），当前：{mods['seed']}。",
                fix_label="恢复随机 (-1)", fix_patch={"seed": -1},
            )
            seed_val = -1
    else:
        seed_raw = req.seed if req.seed is not None else -1
        seed_val_int, seed_ok = _rocm_seedvr2_int_value(seed_raw)
        if not seed_ok or seed_val_int is None or seed_val_int < -1 or seed_val_int > (1 << 64) - 1:
            require(
                False,
                "rocm_video_upscale_seed",
                "随机种子需为 -1 或非负整数。",
                fix_label="恢复随机 (-1)", fix_patch={"seed": -1},
            )
            seed_val = -1
        else:
            seed_val = seed_val_int

    # RelayVSR-only request fields must stay at defaults for SeedVR2.
    try:
        detail_val = float(1.0 if req.detail is None else req.detail)
    except (TypeError, ValueError):
        detail_val = float("nan")
    if not math.isfinite(detail_val) or abs(detail_val - 1.0) > 1e-6:
        require(
            False,
            "rocm_video_upscale_unsupported_field",
            f"SeedVR2 3B 不支持 RelayVSR 参数 detail（当前：{req.detail}）；请恢复默认值 1.0。",
            fix_label="恢复默认", fix_patch={"detail": 1.0},
        )
    interval_raw = req.interval if req.interval is not None else 15
    interval_int, interval_ok = _rocm_seedvr2_int_value(interval_raw)
    if not interval_ok or interval_int is None or interval_int != 15:
        require(
            False,
            "rocm_video_upscale_unsupported_field",
            f"SeedVR2 3B 不支持 RelayVSR 参数 interval（当前：{interval_raw}）；请恢复默认值 15。",
            fix_label="恢复默认", fix_patch={"interval": 15},
        )

    # Resolve 3B checkpoint / reject 7B aliases or filenames.
    matched_rec = _rocm_match_seedvr2_record(scan, base_raw)
    alias_3b = base_low in _ROCM_SEEDVR2_ALIASES
    alias_7b = base_low in _ROCM_SEEDVR2_7B_ALIASES
    matched_variant = _rocm_seedvr2_record_variant(matched_rec) if matched_rec else ""
    want_7b = alias_7b or matched_variant == "7b" or ("7b" in base_name_low and "seedvr2" in base_norm_low)
    if want_7b:
        if target_is_image:
            seven_detail = "ROCm 独立图像超分仅支持 SeedVR2 3B，不支持 SeedVR2 7B Sharp（seedvr2-7b）；请改用 SeedVR2 3B。"
        else:
            seven_detail = "ROCm 独立视频超分仅支持 SeedVR2 3B，不支持 SeedVR2 7B Sharp（seedvr2-7b）；请改用 SeedVR2 3B。"
        require(
            False,
            "rocm_video_upscale_engine",
            seven_detail,
            fix_label="改用 SeedVR2 3B", fix_patch={"upscaler": "seedvr2-3b", "scale": 2.0},
        )
        ckpt_rec = matched_rec if matched_variant == "7b" else None
    else:
        ckpt_rec = matched_rec if matched_variant == "3b" else None
        if ckpt_rec is None and alias_3b:
            ckpt_rec = _rocm_seedvr2_checkpoint(scan, "3b")
        if ckpt_rec is None and ("seedvr2" in base_norm_low or "seedvr2" in base_name_low):
            explicit = _rocm_seedvr2_explicit_record(base_raw)
            if explicit is not None:
                ckpt_rec = explicit
        if ckpt_rec is None and Path(base_raw).is_file():
            explicit = _rocm_seedvr2_explicit_record(base_raw)
            if explicit is not None and _rocm_seedvr2_record_variant(explicit) == "3b":
                ckpt_rec = explicit
        if ckpt_rec is None:
            if target_is_image:
                require(
                    False,
                    "upscaler_ckpt_missing",
                    "未检测到 `SeedVR2 3B` 超分模型权重，请在「模型管家」一键下载配套超分包。",
                    layer="L1",
                )
            else:
                require(
                    False,
                    "upscaler_ckpt_missing",
                    "未检测到 `SeedVR2 3B` 超分模型权重，请在「模型管家」一键下载配套超分包。",
                    layer="L1",
                    fix_label="改用 RelayVSR", fix_patch={"upscaler": "relayvsr", "scale": 2.0},
                )

    # Resolve EMA VAE (stock scan match or explicit `:vae=` override).
    vae_rec: dict[str, Any] | None = None
    vae_override_token = ""
    if "vae" in mods:
        vae_value = str(mods["vae"]).strip()
        vae_rec = _rocm_match_seedvr2_vae(scan, vae_value)
        if vae_rec is None:
            try:
                vae_path = Path(vae_value)
                if vae_path.is_file():
                    vae_rec = {
                        "filename": vae_path.name,
                        "abs_path": str(vae_value).replace("\\", "/"),
                        "family": "seedvr2",
                        "upscale_factor": 2,
                        "from_fallback": True,
                        "_explicit_path": True,
                    }
            except OSError:
                vae_rec = None
        if vae_rec is not None:
            normalized_vae = str(vae_value).replace("\\", "/")
            if ("/" in normalized_vae or vae_rec.get("_explicit_path")):
                vae_override_token = normalized_vae
        if vae_rec is None:
            require(
                False,
                "upscaler_vae_missing",
                f"指定的 SeedVR2 EMA VAE 不存在或未被识别：{vae_value}；请在「模型管家」补全配套 `SeedVR2 3D EMA VAE`。",
                layer="L1",
                fix_label="改用自动匹配 VAE", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
            )
    else:
        vae_rec = _rocm_seedvr2_vae(scan)
        if ckpt_rec is not None and not want_7b and vae_rec is None:
            if target_is_image:
                require(
                    False,
                    "upscaler_vae_missing",
                    "已检测到超分模型，但缺少配套 `SeedVR2 3D EMA VAE`，请在「模型管家」补全对应 VAE。",
                    layer="L1",
                )
            else:
                require(
                    False,
                    "upscaler_vae_missing",
                    "已检测到超分模型，但缺少配套 `SeedVR2 3D EMA VAE`，请在「模型管家」补全对应 VAE。",
                    layer="L1",
                    fix_label="改用 RelayVSR", fix_patch={"upscaler": "relayvsr", "scale": 2.0},
                )

    # Pre-quantized INT8 weights cannot opt out to BF16.
    if (ckpt_rec is not None and not want_7b and q_low == "bf16" and q_low in allowed_quant):
        if "bf16" not in contract["weights"]:
            require(
                False,
                "rocm_video_upscale_quant",
                "当前 ROCm 引擎未声明 SeedVR2 BF16 权重支持（seedvr2_weights）。",
                fix_label="切回 INT8", fix_patch={"quant": "int8"},
            )
        precision = str(ckpt_rec.get("precision") or "").lower()
        if precision == "int8" or (precision not in ("bf16", "fp16") and not ckpt_rec.get("supports_bf16_optout")):
            require(
                False,
                "upscaler_prequant_no_bf16",
                "预压制 INT8 超分权重不支持 `:quant=bf16` 回退。",
                fix_label="切回 INT8", fix_patch={"quant": "int8"},
            )

    # Input may be video or (with seedvr2_image capability) PNG/JPEG/WebP still images.
    if not in_raw:
        if not is_preview:
            require(False, "upscale_input_missing", "请先选择要超分的输入视频或图片文件。",
                    fix_label="选择视频输入", fix_patch={"input_path": ""})
        in_arg = "<input_image>" if target_is_image else "<input_video>"
    else:
        if input_is_image:
            if image_contract is None:
                require(
                    False,
                    "rocm_video_upscale_input",
                    "当前 ROCm 引擎仅支持视频输入的超分（未声明 SeedVR2 3B 静态图像超分 video_upscale.seedvr2_image）；请更新引擎或改用 CUDA 版超分。",
                    fix_label="改用视频输入", fix_patch={"input_path": ""},
                )
            elif in_ext_bare not in image_contract["formats"]:
                require(
                    False,
                    "rocm_video_upscale_input",
                    f"当前 ROCm 引擎不支持图像格式 .{in_ext_bare}；SeedVR2 3B 图像超分支持：{'、'.join('.' + f for f in image_contract['formats'])}。",
                    fix_label="更换支持的图像格式", fix_patch={"input_path": ""},
                )
            elif not is_preview and not Path(in_raw).is_file():
                require(False, "upscale_input_not_found", f"找不到输入文件：{in_raw}",
                        fix_label="重新选择图像输入", fix_patch={"input_path": ""})
        elif not _is_video_path(in_raw):
            require(
                False,
                "rocm_video_upscale_input",
                "ROCm SeedVR2 3B 独立视频超分仅支持视频输入（MP4 / MOV / MKV / WEBM / AVI），不支持图片或其他文件；图片超分请使用 CUDA 版。",
                fix_label="改用视频输入", fix_patch={"input_path": ""},
            )
        elif not is_preview and not Path(in_raw).is_file():
            require(False, "upscale_input_not_found", f"找不到输入文件：{in_raw}",
                    fix_label="重新选择视频输入", fix_patch={"input_path": ""})
        if in_raw.startswith("--"):
            require(False, "rocm_video_upscale_input", "输入路径不能以 -- 开头。",
                    fix_label="重新选择输入路径", fix_patch={"input_path": ""})
        in_arg = in_raw

    out_raw = str(out_path_str or "").strip()
    validate_out = bool(out_raw and out_raw != "<auto>")
    if target_is_image and image_contract is not None:
        allowed_out_exts = ["." + fmt for fmt in image_contract["formats"]]
        if validate_out:
            out_arg = out_raw
            out_suffix = Path(out_arg).suffix.lower()
            if out_suffix not in allowed_out_exts:
                if out_suffix in (".mp4", ".mov", ".mkv", ".webm", ".avi"):
                    out_detail = "SeedVR2 图像超分不能输出视频文件（.mp4 等）；请输出 .png / .jpg / .jpeg / .webp 新文件。"
                else:
                    out_detail = f"SeedVR2 图像超分输出必须为新的 {' / '.join(allowed_out_exts)} 文件。"
                require(False, "rocm_video_upscale_output", out_detail,
                        fix_label="更换图像输出路径")
            if in_raw and in_raw == out_arg:
                require(False, "rocm_video_upscale_output", "输出路径不能与输入图像相同。",
                        fix_label="更换输出路径")
        else:
            default_ext = (
                f".{in_ext_bare}" if in_ext_bare in image_contract["formats"]
                else (".png" if ".png" in allowed_out_exts else allowed_out_exts[0])
            )
            out_arg = (f"outputs/upscales/preview{default_ext}" if is_preview
                       else f"outputs/upscales/output{default_ext}")
    elif validate_out:
        out_arg = out_raw
        if Path(out_arg).suffix.lower() != ".mp4":
            require(False, "rocm_video_upscale_output", "ROCm 独立视频超分输出必须为新的 .mp4 文件。",
                    fix_label="改用 .mp4 输出")
        if in_raw and in_raw == out_arg:
            require(False, "rocm_video_upscale_output", "输出路径不能与输入视频相同。",
                    fix_label="更换输出路径")
    else:
        out_arg = "outputs/upscales/preview.mp4" if is_preview else "outputs/upscales/output.mp4"

    extra_raw = str(req.extra_args or "").strip()
    if extra_raw:
        tokens = parse_extra_cli_args(extra_raw) or extra_raw.split()
        token_text = " ".join(tokens)
        extra_scope = "独立图像超分" if target_is_image else "独立视频超分"
        require(
            False,
            "rocm_video_upscale_extra",
            f"ROCm SeedVR2 3B {extra_scope}不支持附加 CLI 参数（{token_text}）；--preview / --prompt / --checkpoint 等不兼容参数不会被传给引擎。",
            fix_label="清空附加参数", fix_patch={"extra_args": ""},
        )

    if target_is_image:
        crf_val = 16
        crf_req, crf_req_ok = _rocm_seedvr2_int_value(req.crf if req.crf is not None else 16)
        if not crf_req_ok or crf_req != 16:
            require(
                False,
                "rocm_video_upscale_format",
                f"SeedVR2 单帧图像超分不使用视频 CRF（当前：{req.crf}）；请保持默认 16。",
                fix_label="恢复默认 16", fix_patch={"crf": 16},
            )
        pix = "yuv420p"
        pix_req = str(req.pix_fmt or "yuv420p").strip().lower()
        if pix_req != "yuv420p":
            require(
                False,
                "rocm_video_upscale_format",
                f"SeedVR2 单帧图像超分不使用视频像素格式（当前：{req.pix_fmt}）；请保持默认 yuv420p。",
                fix_label="恢复 yuv420p", fix_patch={"pix_fmt": "yuv420p"},
            )
    else:
        crf_raw = req.crf if req.crf is not None else 16
        crf_val_int, crf_ok = _rocm_seedvr2_int_value(crf_raw)
        if not crf_ok or crf_val_int is None or not (0 <= crf_val_int <= 51):
            require(False, "rocm_video_upscale_format", "CRF 需为 0–51 的整数。",
                    fix_label="恢复默认 16", fix_patch={"crf": 16})
            crf_val = 16
        else:
            crf_val = crf_val_int

        pix = str(req.pix_fmt or "yuv420p").strip().lower()
        allowed_pix_raw = vu.get("pix_fmt")
        allowed_pix = ([str(x).lower() for x in allowed_pix_raw if isinstance(x, str)]
                       if isinstance(allowed_pix_raw, list) and allowed_pix_raw else list(_ROCM_UPSCALE_PIX_FMTS))
        if pix not in _ROCM_UPSCALE_PIX_FMTS or pix not in allowed_pix:
            require(
                False,
                "rocm_video_upscale_format",
                f"当前 ROCm 引擎不支持像素格式 {pix}；仅支持 yuv420p / yuv444p。",
                fix_label="恢复 yuv420p", fix_patch={"pix_fmt": "yuv420p"},
            )
            pix = "yuv420p"

    gpu_limit_raw = req.gpu_limit if req.gpu_limit is not None else cfg.get("gpu_limit", 0)
    try:
        gpu_limit = int(gpu_limit_raw or 0)
    except (TypeError, ValueError):
        gpu_limit = 0
    if gpu_limit != 0:
        gpu_scope = "独立图像超分" if target_is_image else "独立视频超分"
        require(
            False,
            "rocm_video_upscale_gpu_limit",
            f"ROCm {gpu_scope}不支持 --gpu-limit，请关闭 GPU 占用上限。",
            fix_label="关闭 GPU 上限", fix_patch={"gpu_limit": 0},
        )
        gpu_limit = 0

    ffmpeg = ""
    ffprobe = ""
    if not target_is_image:
        ffmpeg = app_attr("find_tool", _find_tool)("ffmpeg")
        ffprobe = app_attr("find_tool", _find_tool)("ffprobe")
        require(bool(ffmpeg), "rocm_video_upscale_ffmpeg", "请安装包含 libx264 与 AAC 的 FFmpeg。",
                fix_label="安装 FFmpeg")
        require(bool(ffprobe), "rocm_video_upscale_ffprobe", "需要 ffprobe 读取并核对输入/输出视频。",
                fix_label="安装 ffprobe")

    policy = cfg.get("vram_policy", "auto")
    mode = cfg.get("vram_budget_mode", "recommended")
    vram_budget = ""
    if mode == "custom" and cfg.get("vram_budget_custom_gb"):
        vram_budget = _format_vram_budget_gb(float(cfg["vram_budget_custom_gb"]))
    elif mode == "low" or policy == "low_vram":
        vram_budget = compute_vram_budget_presets(float(doc.get("vram_total_gb") or 0))["low_flag"]
    if vram_budget and vu.get("vram_budget") is False:
        require(False, "rocm_video_upscale_vram_budget", "当前 ROCm 引擎不支持 --vram-budget。",
                fix_label="关闭显存预算")

    models_dir = str(cfg.get("models_dir") or "")
    extra_roots = app_attr("_fallback_model_roots", _fallback_model_roots)(cfg, doc)
    ckpt_token = _rocm_seedvr2_asset_token(ckpt_rec, scan.get("available_upscalers") or []) if ckpt_rec else ""
    if ckpt_rec is not None and not ckpt_rec.get("_explicit_path"):
        raw_token = str(base_raw or "").replace("\\", "/")
        abs_norm = str(ckpt_rec.get("abs_path") or "").replace("\\", "/")
        if raw_token and (
            raw_token.startswith("/")
            or re.match(r"^[A-Za-z]:/", raw_token)
            or (abs_norm and raw_token.lower() == abs_norm.lower())
        ):
            ckpt_token = raw_token
    if not ckpt_token:
        if base_low in _ROCM_SEEDVR2_ALIASES:
            ckpt_token = "seedvr2-3b"
        else:
            ckpt_token = str(base_raw or "").replace("\\", "/")
    vae_token = vae_override_token or (_rocm_seedvr2_asset_token(vae_rec, []) if vae_rec else "")

    spec_parts = [ckpt_token, "x2"]
    if q_low == "bf16":
        spec_parts.append("quant=bf16")
    if cf != "lab":
        spec_parts.append(f"color-fix={cf}")
    if batch_val > 0:
        spec_parts.append(f"batch={batch_val}")
    if overlap_val != 2:
        spec_parts.append(f"overlap={overlap_val}")
    if tile_val != 0:
        spec_parts.append(f"tile={tile_val}")
    if tile_val != 0 or tile_overlap_val != 64:
        spec_parts.append(f"tile-overlap={tile_overlap_val}")
    if abs(noise_val - 1.0) > 1e-9:
        spec_parts.append(f"noise={noise_val:g}")
    # Seed carrier: the native SeedVR2 parser rejects `--seed N` together with
    # `:seed=N`, so a resolved non-negative seed is emitted only once, inside
    # the `--upscaler` spec (matching upstream `_build_upscaler_cli_spec`).
    # `-1` (random) emits neither carrier.  A `:seed=N` modifier overrides
    # `req.seed` when both are given.
    if seed_val >= 0:
        spec_parts.append(f"seed={seed_val}")
    upscaler_spec = ":".join(spec_parts)

    ram_flags = compute_ram_budget_flags(cfg, spill_dir_supported=False)
    dev_flags = app_attr("_device_cli_flags", _device_cli_flags)(doc, cfg)
    models_args = (["--models", models_dir.replace("\\", "/")] if models_dir and not extra_roots else [])
    cmd: list[str] = []
    if not conflicts:
        cmd = [str(_tela_exe()), "render", *dev_flags, "-i", in_arg, "--upscaler", upscaler_spec, *models_args]
        if vae_token:
            cmd += ["--vae", vae_token]
        if vram_budget:
            cmd += ["--vram-budget", vram_budget]
        cmd += ram_flags
        if not target_is_image:
            cmd += ["--ffmpeg", str(ffmpeg or "ffmpeg"), "--ffprobe", str(ffprobe or "ffprobe")]
            if crf_val != 16:
                cmd += ["--crf", str(crf_val)]
            if pix != "yuv420p":
                cmd += ["--pix-fmt", pix]
        cmd += ["-o", out_arg]

    if target_is_image:
        validated = bool(image_contract.get("device_validated")) if image_contract else False
        summary = (
            f"ROCm 独立图像超分 (SeedVR2 3B 图像 ×2 · {'已实机验证' if validated else '未实机验证'})"
            + (f" · 显存预算 {vram_budget}" if vram_budget else "")
        )
    else:
        validated = bool(contract.get("device_validated"))
        summary = (
            f"ROCm 独立视频超分 (SeedVR2 3B ×2 · {'已实机验证' if validated else '未实机验证'})"
            + (f" · 显存预算 {vram_budget}" if vram_budget else "")
        )
    if conflicts:
        summary = conflicts[0]["message"]
    eff = {
        "upscaler": upscaler_spec,
        "upscaler_spec": upscaler_spec,
        "spec": upscaler_spec,
        "upscaler_family": "seedvr2",
        "scale": scale_val,
        "quant": q_low,
        "color_fix": cf,
        "batch": batch_val,
        "batch_size": batch_val,
        "overlap": overlap_val,
        "tile": tile_val,
        "tile_overlap": tile_overlap_val,
        "noise": noise_val,
        "vae": vae_token,
        "seed": seed_val,
        "crf": crf_val,
        "pix_fmt": pix,
        "gpu_limit": gpu_limit,
        "gpu_device": int(doc.get("gpu_device") or 0),
        "gpu_count": int(doc.get("gpu_count") or 1),
        "vram_budget": vram_budget,
        "device_validated": validated,
        "seedvr2_device_validated": bool(contract.get("device_validated")),
        "model": "seedvr2-3b",
        "rocm_video_upscale": True,
        "rocm_seedvr2": True,
    }
    if target_is_image and image_contract is not None:
        eff.update({
            "target": "image",
            "image": True,
            "formats": list(image_contract["formats"]),
            "image_formats": list(image_contract["formats"]),
            "image_modes": ["x2"],
            "image_modifiers": list(image_contract["modifiers"]),
            "single_frame": True,
            "batch": 0,
            "batch_size": 0,
            "overlap": 2,
            "crf": None,
            "pix_fmt": None,
            "seedvr2_image_device_validated": validated,
            "rocm_seedvr2_image": True,
        })
    return {
        "ok": not conflicts,
        "cmd": cmd,
        "cmd_display": _format_cmd_display(cmd) if cmd else "",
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


def _compile_rocm_relayvsr_image_upscale(
    req: 'UpscaleReq',
    cfg: dict[str, Any],
    doc: dict[str, Any],
    vu: dict[str, Any],
    scan: dict[str, Any],
    raw_up: str,
    base_raw: str,
    mod_tokens: list[str],
    conflicts: list[dict[str, Any]],
    *,
    out_path_str: str = "<auto>",
    is_preview: bool = False,
) -> dict[str, Any]:
    """Standalone ROCm RelayVSR still-image upscale compiler.

    Accepts PNG/JPEG/WebP still images with RelayVSR x2/x4 (aliases, weight
    filename/path plus `:x2|:x4`, `:quant=`, `:detail=`, `:interval=`, `:vae=`
    and `:seed=` modifiers) only when the engine declares the RelayVSR image
    contract.  Still images need no ffmpeg/ffprobe and never emit video-only
    flags such as `--crf`/`--pix-fmt`.
    """

    def require(ok: Any, cid: str, detail: str, layer: str = "L0",
                fix_label: str = "", fix_patch: dict[str, Any] | None = None) -> None:
        if not ok:
            _add_conflict(conflicts, cid=cid, layer=layer, severity="error", hard=True,
                          message=detail, fix_label=fix_label, fix_patch=fix_patch)

    contract = _rocm_relayvsr_image_contract(vu)
    if contract is None:
        require(
            False,
            "rocm_video_upscale_input",
            "当前 ROCm 引擎仅支持视频输入的超分（未声明 RelayVSR 静态图像超分能力 image/relayvsr_image）；图片超分请更新引擎或改用 SeedVR2 3B / CUDA 版。",
            fix_label="改用视频输入", fix_patch={"input_path": ""},
        )
        return _rocm_upscale_failure_plan(
            conflicts, doc, family="relayvsr", spec=str(raw_up or ""),
            effective_extra={"target": "image", "image": True},
        )
    if not _rocm_relayvsr_image_route_supported(vu):
        require(
            False,
            "rocm_video_upscale_engine",
            "当前 ROCm 引擎未声明 RelayVSR 独立图像超分能力（video_upscale.models 需包含 relayvsr）；可改用 SeedVR2 3B 或更新引擎。",
            fix_label="改用 SeedVR2 3B", fix_patch={"upscaler": "seedvr2-3b", "scale": 2.0},
        )
        return _rocm_upscale_failure_plan(
            conflicts, doc, family="relayvsr", spec=str(raw_up or ""),
            effective_extra={"target": "image", "image": True},
        )

    raw_norm = str(raw_up or "").replace("\\", "/")
    base_norm = str(base_raw or "").replace("\\", "/")
    base_norm_low = base_norm.lower()
    base_name_low = Path(base_norm_low).name if base_norm_low else ""
    base_low = base_norm_low.strip()
    if not base_low:
        base_low = "relayvsr"
        base_norm_low = "relayvsr"

    # Parse `:x2|:x4` and keyed RelayVSR modifiers from the upscaler spec.
    mods: dict[str, str] = {}
    scale_mod: int | None = None
    scale_mod_seen = False
    declared_modifiers = set(contract["modifiers"])
    allowed_keys = {k for k in _ROCM_RELAYVSR_IMAGE_MODIFIER_KEYS if k in declared_modifiers}
    modifier_help = "、".join(contract["modifiers"])
    for token in mod_tokens:
        tok = str(token or "").strip()
        if not tok:
            require(
                False, "rocm_video_upscale_modifier",
                "RelayVSR --upscaler 修饰符不能为空。",
                fix_label="移除空修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
            )
            continue
        if "=" not in tok:
            low = tok.lower()
            if low[:1] == "x" and len(low) > 1:
                if scale_mod_seen:
                    require(
                        False, "rocm_video_upscale_scale",
                        "RelayVSR 倍率修饰符重复。",
                        fix_label="移除重复倍率", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
                    )
                    continue
                scale_mod_seen = True
                if low not in ("x2", "x4"):
                    require(
                        False, "rocm_video_upscale_scale",
                        f"RelayVSR 图像超分仅支持 ×2 或 ×4，当前倍率修饰符无效：{tok}。",
                        fix_label="设为 ×2 或 ×4",
                    )
                    continue
                scale_mod = int(low[1:])
                continue
            require(
                False, "rocm_video_upscale_modifier",
                f"未知的 RelayVSR 修饰符：{tok}；可用：{modifier_help}。",
                fix_label="移除未知修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
            )
            continue
        key_raw, value_raw = tok.split("=", 1)
        key = key_raw.strip().lower().replace("_", "-")
        value = value_raw.strip()
        if not key or not value:
            require(
                False, "rocm_video_upscale_modifier",
                f"RelayVSR 修饰符格式无效：{tok}（键和值不能为空）。",
                fix_label="修正修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
            )
            continue
        if key not in _ROCM_RELAYVSR_IMAGE_MODIFIER_KEYS:
            require(
                False, "rocm_video_upscale_modifier",
                f"未知的 RelayVSR 修饰符 `{key}={value}`；可用：{modifier_help}。",
                fix_label="移除未知修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
            )
            continue
        if key not in allowed_keys:
            require(
                False, "rocm_video_upscale_modifier",
                f"当前 ROCm 引擎的图像超分不支持修饰符 `{key}`；可用：{modifier_help}。",
                fix_label="移除该修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
            )
            continue
        if key in mods:
            require(
                False, "rocm_video_upscale_modifier",
                f"重复的 RelayVSR 修饰符：{key}。",
                fix_label="移除重复修饰符", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
            )
            continue
        mods[key] = value

    # Requested scale (2 or 4).
    raw_scale_req = req.scale if req.scale is not None else 2.0
    try:
        req_scale_float = float(raw_scale_req)
    except (TypeError, ValueError):
        req_scale_float = float("nan")
    scale_ok = (
        math.isfinite(req_scale_float)
        and abs(req_scale_float - round(req_scale_float)) < 1e-6
        and int(round(req_scale_float)) in _ROCM_RELAYVSR_IMAGE_MODES
    )
    if scale_ok:
        req_scale = int(round(req_scale_float))
    else:
        req_scale = 2
        require(
            False, "rocm_video_upscale_scale",
            f"ROCm RelayVSR 图像超分仅支持 2× 或 4×，当前倍率：{raw_scale_req}。",
            fix_label="设为 2×", fix_patch={"scale": 2.0},
        )

    # Match a scanned RelayVSR checkpoint by filename/path.
    matched_by_name: dict[str, Any] | None = None
    for rec in scan.get("available_upscalers") or []:
        if not isinstance(rec, dict) or str(rec.get("family") or "").lower() != "relayvsr":
            continue
        if rec.get("compatible") is False:
            continue
        fn = str(rec.get("filename") or "").replace("\\", "/").lower()
        ap = str(rec.get("abs_path") or "").replace("\\", "/").lower()
        if base_norm_low and (
            base_norm_low == fn
            or base_norm_low == ap
            or base_name_low == Path(fn).name
            or (ap and base_name_low == Path(ap).name)
        ):
            matched_by_name = rec
            break

    base_constraint: int | None = None
    if matched_by_name is not None:
        base_constraint = _rocm_upscale_record_scale(matched_by_name, "scale_factor")
    elif base_low in ("relayvsr-x4", "relayvsr_x4"):
        base_constraint = 4
    elif base_low in ("relayvsr-x2", "relayvsr_x2"):
        base_constraint = 2
    elif base_low in ("relayvsr", "relayvsr-x2", "relayvsr_x2", "relayvsr-x4", "relayvsr_x4"):
        base_constraint = None
    else:
        require(
            False, "rocm_video_upscale_engine",
            f"不支持的超分引擎或模型：{raw_up}；ROCm 图像超分仅支持 RelayVSR（relayvsr / relayvsr-x2 / relayvsr-x4 / 权重文件名）与 SeedVR2 3B。",
            fix_label="改用 RelayVSR", fix_patch={"upscaler": "relayvsr", "scale": 2.0},
        )
        return _rocm_upscale_failure_plan(
            conflicts, doc, family="relayvsr", spec=str(raw_up or ""),
            effective_extra={"target": "image", "image": True},
        )

    want_scale = 2
    if base_constraint is not None:
        if scale_mod is not None and scale_mod != base_constraint:
            require(
                False, "rocm_video_upscale_scale",
                f"所选 RelayVSR 模型固定为 ×{base_constraint}，与倍率修饰符 x{scale_mod} 不一致；请选择匹配的倍率。",
                fix_label=f"设为 ×{base_constraint}", fix_patch={"scale": float(base_constraint)},
            )
        want_scale = base_constraint
        if scale_mod is None and scale_ok and req_scale != base_constraint:
            if base_low in ("relayvsr-x4", "relayvsr_x4"):
                detail = "RelayVSR ×4 固定为 4×，请将倍率设为 4×。"
            elif base_low in ("relayvsr-x2", "relayvsr_x2"):
                detail = "RelayVSR ×2 固定为 2×，4× 请选择 RelayVSR ×4。"
            else:
                detail = f"所选 RelayVSR 权重为 ×{base_constraint}，与请求倍率 ×{req_scale} 不一致；请选择匹配的引擎和倍率。"
            require(False, "rocm_video_upscale_scale", detail,
                    fix_label=f"设为 ×{base_constraint}", fix_patch={"scale": float(base_constraint)})
    elif scale_mod is not None:
        want_scale = scale_mod
    else:
        want_scale = 4 if (scale_ok and req_scale == 4) else 2

    if want_scale not in contract["modes"]:
        require(
            False, "rocm_video_upscale_scale",
            f"当前 ROCm 引擎未声明 ×{want_scale} RelayVSR 图像超分倍率（relayvsr_image_modes={contract['modes']}）。",
            fix_label="设为 2×", fix_patch={"scale": 2.0},
        )

    ckpt_rec = (
        matched_by_name
        if matched_by_name is not None
        and _rocm_upscale_record_scale(matched_by_name, "scale_factor") == want_scale
        else _rocm_relayvsr_checkpoint(scan, want_scale)
    )
    label = f"RelayVSR ×{want_scale}"
    if not ckpt_rec:
        require(
            False, "upscaler_ckpt_missing",
            f"未检测到 `{label}` 图像超分模型权重，请在「模型管家」一键下载配套超分包。",
            layer="L1",
        )

    # Resolve Flash VAE (auto scan match or explicit `:vae=` override).
    vae_rec: dict[str, Any] | None = None
    vae_override_token = ""
    vae_missing_reported = False
    if "vae" in mods:
        vae_value = str(mods["vae"]).strip()
        raw_vae_norm = vae_value.replace("\\", "/")
        raw_vae_low = raw_vae_norm.lower()
        raw_vae_name = Path(raw_vae_norm).name.lower() if raw_vae_norm else ""
        matched_vae: dict[str, Any] | None = None
        for rec in scan.get("available_upscaler_vaes") or []:
            if not isinstance(rec, dict):
                continue
            if str(rec.get("family") or "").lower() != "relayvsr":
                continue
            fn = str(rec.get("filename") or "").replace("\\", "/").lower()
            ap = str(rec.get("abs_path") or "").replace("\\", "/").lower()
            if raw_vae_low and (
                raw_vae_low == fn
                or raw_vae_low == ap
                or raw_vae_name == Path(fn).name
                or (ap and raw_vae_name == Path(ap).name)
            ):
                matched_vae = rec
                break
        if matched_vae is not None:
            key = "upscale_factor" if matched_vae.get("upscale_factor") is not None else "scale_factor"
            matched_scale = _rocm_upscale_record_scale(matched_vae, key)
            if matched_scale != want_scale:
                require(
                    False, "upscaler_vae_missing",
                    f"指定的 RelayVSR VAE 与 ×{want_scale} 倍率不匹配：{vae_value}；请补全 `{label} Flash VAE`。",
                    layer="L1",
                    fix_label="改用自动匹配 VAE", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
                )
                vae_missing_reported = True
            else:
                vae_rec = matched_vae
                vae_override_token = raw_vae_norm
        else:
            try:
                vae_path = Path(vae_value)
                if vae_path.is_file():
                    vae_rec = {
                        "filename": vae_path.name,
                        "abs_path": raw_vae_norm,
                        "family": "relayvsr",
                        "upscale_factor": want_scale,
                        "from_fallback": True,
                        "_explicit_path": True,
                    }
                    vae_override_token = raw_vae_norm
            except OSError:
                vae_rec = None
        if vae_rec is None and not vae_missing_reported:
            require(
                False, "upscaler_vae_missing",
                f"指定的 RelayVSR Flash VAE 不存在或未被识别：{vae_value}；请在「模型管家」补全配套 `{label} Flash VAE`。",
                layer="L1",
                fix_label="改用自动匹配 VAE", fix_patch={"upscaler": str(base_raw or "").replace("\\", "/")},
            )
    else:
        vae_rec = _rocm_relayvsr_vae(scan, want_scale)
        if ckpt_rec is not None and vae_rec is None:
            require(
                False, "upscaler_vae_missing",
                f"已检测到超分模型，但缺少配套 `{label} Flash VAE`，请在「模型管家」补全对应 VAE。",
                layer="L1",
            )

    # Weight precision / pre-quantized INT8 cannot opt out to BF16.
    q_raw = mods.get("quant", req.quant if req.quant is not None else "int8")
    q_low = str(q_raw).strip().lower() or "auto"
    allowed_quant_raw = vu.get("quant")
    allowed_quant = (
        [str(x).lower() for x in allowed_quant_raw if isinstance(x, str)]
        if isinstance(allowed_quant_raw, list) and allowed_quant_raw
        else list(_ROCM_UPSCALE_QUANT_MODES)
    )
    if q_low not in _ROCM_UPSCALE_QUANT_MODES or q_low not in allowed_quant:
        require(
            False, "rocm_video_upscale_quant",
            f"当前 ROCm 引擎不支持 RelayVSR 图像权重精度 {q_low}；可用：{'、'.join(allowed_quant)}。",
            fix_label="切回 INT8", fix_patch={"quant": "int8"},
        )
        q_low = "int8"
    if ckpt_rec and q_low == "bf16":
        precision = str(ckpt_rec.get("precision") or "").lower()
        if precision == "int8" or (precision not in ("bf16", "fp16") and not ckpt_rec.get("supports_bf16_optout")):
            require(
                False, "upscaler_prequant_no_bf16",
                "预压制 INT8 超分权重不支持 `:quant=bf16` 回退。",
                fix_label="切回 INT8", fix_patch={"quant": "int8"},
            )

    # Detail (0..1).
    detail_raw = mods.get("detail", req.detail if req.detail is not None else 1.0)
    detail_val, detail_ok = _rocm_seedvr2_float_value(detail_raw)
    if not detail_ok or detail_val is None or not (0.0 <= detail_val <= 1.0):
        require(
            False, "rocm_video_upscale_detail",
            f"RelayVSR 细节强化 detail 需为 0–1 之间的数字，当前：{detail_raw}。",
            fix_label="恢复默认 1.0", fix_patch={"detail": 1.0},
        )
        detail_val = 1.0

    # Interval (>= 1).
    interval_raw = mods.get("interval", req.interval if req.interval is not None else 15)
    interval_val, interval_ok = _rocm_seedvr2_int_value(interval_raw)
    if not interval_ok or interval_val is None or interval_val < 1:
        require(
            False, "rocm_video_upscale_interval",
            f"RelayVSR 关键帧步距 interval 必须为不小于 1 的整数，当前：{interval_raw}。",
            fix_label="恢复默认 15", fix_patch={"interval": 15},
        )
        interval_val = 15

    # Seed: only the `:seed=N` spec carrier is emitted for still images.
    if "seed" in mods:
        seed_val, seed_ok = _rocm_seedvr2_int_value(mods["seed"])
        if not seed_ok or seed_val is None or seed_val < 0 or seed_val > (1 << 64) - 1:
            require(
                False, "rocm_video_upscale_seed",
                f"RelayVSR 图像随机种子需为非负整数（0–{(1 << 64) - 1}），当前：{mods['seed']}。",
                fix_label="恢复随机 (-1)", fix_patch={"seed": -1},
            )
            seed_val = -1
    else:
        seed_raw = req.seed if req.seed is not None else -1
        seed_val_int, seed_ok = _rocm_seedvr2_int_value(seed_raw)
        if not seed_ok or seed_val_int is None or seed_val_int < -1 or seed_val_int > (1 << 64) - 1:
            require(
                False, "rocm_video_upscale_seed",
                "随机种子需为 -1 或非负整数。",
                fix_label="恢复随机 (-1)", fix_patch={"seed": -1},
            )
            seed_val = -1
        else:
            seed_val = seed_val_int

    # SeedVR2-only request fields must stay at defaults for RelayVSR.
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
        require(
            False, "rocm_video_upscale_seedvr2",
            f"ROCm RelayVSR 图像超分不支持 SeedVR2 专用参数：{', '.join(unsupported_seedvr2)}。请恢复默认值。",
            fix_label="恢复默认",
        )

    # Video-only encoding fields are not applicable to still images.
    crf_req, crf_req_ok = _rocm_seedvr2_int_value(req.crf if req.crf is not None else 16)
    if not crf_req_ok or crf_req != 16:
        require(
            False, "rocm_video_upscale_format",
            f"RelayVSR 单帧图像超分不使用视频 CRF（当前：{req.crf}）；请保持默认 16。",
            fix_label="恢复默认 16", fix_patch={"crf": 16},
        )
    pix_req = str(req.pix_fmt or "yuv420p").strip().lower()
    if pix_req != "yuv420p":
        require(
            False, "rocm_video_upscale_format",
            f"RelayVSR 单帧图像超分不使用视频像素格式（当前：{req.pix_fmt}）；请保持默认 yuv420p。",
            fix_label="恢复 yuv420p", fix_patch={"pix_fmt": "yuv420p"},
        )

    gpu_limit_raw = req.gpu_limit if req.gpu_limit is not None else cfg.get("gpu_limit", 0)
    try:
        gpu_limit = int(gpu_limit_raw or 0)
    except (TypeError, ValueError):
        gpu_limit = 0
    if gpu_limit != 0:
        require(
            False, "rocm_video_upscale_gpu_limit",
            "ROCm 独立图像超分不支持 --gpu-limit，请关闭 GPU 占用上限。",
            fix_label="关闭 GPU 上限", fix_patch={"gpu_limit": 0},
        )
        gpu_limit = 0

    # Input image: PNG/JPEG/WebP subset declared by the engine.
    in_raw = str(req.input_path or "").strip()
    in_ext_bare = _rocm_relayvsr_image_input_ext(in_raw)
    if not in_raw:
        if not is_preview:
            require(
                False, "upscale_input_missing", "请先选择要超分的输入视频或图片文件。",
                fix_label="选择图像输入", fix_patch={"input_path": ""},
            )
        in_arg = "<input_image>"
    else:
        if not in_ext_bare:
            require(
                False, "rocm_video_upscale_input",
                f"ROCm RelayVSR 图像超分仅支持图片输入（{'、'.join('.' + f for f in contract['formats'])}）。",
                fix_label="更换支持的图像格式", fix_patch={"input_path": ""},
            )
        elif in_ext_bare not in contract["formats"]:
            require(
                False, "rocm_video_upscale_input",
                f"当前 ROCm 引擎不支持图像格式 .{in_ext_bare}；RelayVSR 图像超分支持：{'、'.join('.' + f for f in contract['formats'])}。",
                fix_label="更换支持的图像格式", fix_patch={"input_path": ""},
            )
        elif not is_preview and not Path(in_raw).is_file():
            require(
                False, "upscale_input_not_found", f"找不到输入文件：{in_raw}",
                fix_label="重新选择图像输入", fix_patch={"input_path": ""},
            )
        if in_raw.startswith("--"):
            require(
                False, "rocm_video_upscale_input", "输入路径不能以 -- 开头。",
                fix_label="重新选择输入路径", fix_patch={"input_path": ""},
            )
        in_arg = in_raw

    # Output image: same format subset; never overwrite the input or emit video.
    allowed_out_exts = ["." + fmt for fmt in contract["formats"]]
    out_raw = str(out_path_str or "").strip()
    validate_out = bool(out_raw and out_raw != "<auto>")
    if validate_out:
        out_arg = out_raw
        out_suffix = Path(out_arg).suffix.lower()
        if out_suffix not in allowed_out_exts:
            if out_suffix in (".mp4", ".mov", ".mkv", ".webm", ".avi"):
                out_detail = "RelayVSR 图像超分不能输出视频文件（.mp4 等）；请输出 .png / .jpg / .jpeg / .webp 新文件。"
            else:
                out_detail = f"RelayVSR 图像超分输出必须为新的 {' / '.join(allowed_out_exts)} 文件。"
            require(
                False, "rocm_video_upscale_output", out_detail,
                fix_label="更换图像输出路径",
            )
        if in_raw and (in_raw == out_arg or _same_rocm_media_path(in_raw, out_arg)):
            require(
                False, "rocm_video_upscale_output", "输出路径不能与输入图像相同。",
                fix_label="更换输出路径",
            )
    else:
        default_ext = (
            f".{in_ext_bare}" if in_ext_bare in contract["formats"]
            else (".png" if ".png" in allowed_out_exts else allowed_out_exts[0])
        )
        out_arg = (
            f"outputs/upscales/preview{default_ext}" if is_preview
            else f"outputs/upscales/output{default_ext}"
        )

    extra_raw = str(req.extra_args or "").strip()
    if extra_raw:
        tokens = parse_extra_cli_args(extra_raw) or extra_raw.split()
        token_text = " ".join(tokens)
        require(
            False, "rocm_video_upscale_extra",
            f"ROCm RelayVSR 独立图像超分不支持附加 CLI 参数（{token_text}）；--preview / --prompt / --checkpoint 等不兼容参数不会被传给引擎。",
            fix_label="清空附加参数", fix_patch={"extra_args": ""},
        )

    policy = cfg.get("vram_policy", "auto")
    mode = cfg.get("vram_budget_mode", "recommended")
    vram_budget = ""
    if mode == "custom" and cfg.get("vram_budget_custom_gb"):
        vram_budget = _format_vram_budget_gb(float(cfg["vram_budget_custom_gb"]))
    elif mode == "low" or policy == "low_vram":
        vram_budget = compute_vram_budget_presets(float(doc.get("vram_total_gb") or 0))["low_flag"]
    if vram_budget and vu.get("vram_budget") is False:
        require(
            False, "rocm_video_upscale_vram_budget",
            "当前 ROCm 引擎不支持 --vram-budget。",
            fix_label="关闭显存预算",
        )

    models_dir = str(cfg.get("models_dir") or "")
    extra_roots = app_attr("_fallback_model_roots", _fallback_model_roots)(cfg, doc)
    ckpt_token = _rocm_upscale_asset_token(ckpt_rec, scan.get("available_upscalers") or []) if ckpt_rec else ""
    if ckpt_rec is not None and not ckpt_rec.get("_explicit_path"):
        raw_token = str(base_raw or "").replace("\\", "/")
        abs_norm = str(ckpt_rec.get("abs_path") or "").replace("\\", "/")
        if raw_token and (
            raw_token.startswith("/")
            or re.match(r"^[A-Za-z]:/", raw_token)
            or (abs_norm and raw_token.lower() == abs_norm.lower())
        ):
            ckpt_token = raw_token
    if not ckpt_token:
        if base_low in ("relayvsr", "relayvsr-x2", "relayvsr_x2", "relayvsr-x4", "relayvsr_x4"):
            ckpt_token = "relayvsr-x4" if want_scale == 4 else "relayvsr"
        else:
            ckpt_token = str(base_raw or "").replace("\\", "/")
    vae_token = vae_override_token or (_rocm_upscale_asset_token(vae_rec, []) if vae_rec else "")

    spec_parts = [ckpt_token, f"x{want_scale}"]
    if "quant" in mods or q_low != "int8":
        spec_parts.append(f"quant={q_low}")
    if "detail" in mods or abs(detail_val - 1.0) > 1e-9:
        spec_parts.append(f"detail={detail_val:g}")
    if "interval" in mods or interval_val != 15:
        spec_parts.append(f"interval={interval_val}")
    if seed_val >= 0:
        spec_parts.append(f"seed={seed_val}")
    upscaler_spec = ":".join(spec_parts)

    ram_flags = compute_ram_budget_flags(cfg, spill_dir_supported=False)
    dev_flags = app_attr("_device_cli_flags", _device_cli_flags)(doc, cfg)
    models_args = (["--models", models_dir.replace("\\", "/")] if models_dir and not extra_roots else [])
    cmd: list[str] = []
    if not conflicts:
        cmd = [str(_tela_exe()), "render", *dev_flags, "-i", in_arg, "--upscaler", upscaler_spec, *models_args]
        if vae_token:
            cmd += ["--vae", vae_token]
        if vram_budget:
            cmd += ["--vram-budget", vram_budget]
        cmd += ram_flags
        cmd += ["-o", out_arg]

    validated = bool(contract.get("device_validated"))
    summary = (
        f"ROCm 独立图像超分 (RelayVSR 图像 ×{want_scale} · {'已实机验证' if validated else '未实机验证'})"
        + (f" · 显存预算 {vram_budget}" if vram_budget else "")
    )
    if conflicts:
        summary = conflicts[0]["message"]
    eff = {
        "upscaler": upscaler_spec,
        "upscaler_spec": upscaler_spec,
        "spec": upscaler_spec,
        "upscaler_family": "relayvsr",
        "scale": float(want_scale),
        "quant": q_low,
        "detail": detail_val,
        "interval": interval_val,
        "vae": vae_token,
        "seed": seed_val,
        "crf": None,
        "pix_fmt": None,
        "gpu_limit": gpu_limit,
        "gpu_device": int(doc.get("gpu_device") or 0),
        "gpu_count": int(doc.get("gpu_count") or 1),
        "vram_budget": vram_budget,
        "device_validated": validated,
        "relayvsr_image_device_validated": validated,
        "model": "relayvsr",
        "rocm_video_upscale": True,
        "rocm_relayvsr_image": True,
        "relayvsr_image": True,
        "target": "image",
        "image": True,
        "formats": list(contract["formats"]),
        "image_formats": list(contract["formats"]),
        "image_modes": [f"x{s}" for s in contract["modes"]],
        "image_modifiers": list(contract["modifiers"]),
        "single_frame": bool(contract.get("single_frame", True)),
    }
    return {
        "ok": not conflicts,
        "cmd": cmd,
        "cmd_display": _format_cmd_display(cmd) if cmd else "",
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


def _compile_rocm_upscale(
    req: 'UpscaleReq',
    cfg: dict[str, Any],
    doc: dict[str, Any],
    *,
    out_path_str: str = "<auto>",
    is_preview: bool = False,
) -> dict[str, Any]:
    """Standalone ROCm RelayVSR/SeedVR2 video upscale compiler (`tela render -i VIDEO --upscaler ... -o NEW.mp4`).

    The ROCm standalone whitelist rejects `--preview`, `--preview-dir`, `--prompt`,
    `--checkpoint`, `--gpu-limit`, `--spill-dir` and every chained-generation flag.
    This compiler emits only flags accepted by the native contract and reports
    conflicts with readable messages instead of passing unsupported options.
    """
    conflicts: list[dict[str, Any]] = []

    def require(ok: Any, cid: str, detail: str, layer: str = "L0") -> None:
        if not ok:
            _add_conflict(conflicts, cid=cid, layer=layer, severity="error", hard=True, message=detail)

    vu = _rocm_video_upscale_capability(doc)
    if not vu:
        require(False, "rocm_workflow_missing",
                "当前 ROCm 引擎不支持独立视频超分（需要声明 video_upscale 的 RelayVSR 或 SeedVR2 独立超分能力）；CUDA 版超分不受影响。")
        return {
            "ok": False,
            "cmd": [],
            "cmd_display": "",
            "effective": {"upscaler": "", "upscaler_family": "", "scale": 2.0, "gpu_limit": 0,
                          "gpu_device": int(doc.get("gpu_device") or 0), "gpu_count": int(doc.get("gpu_count") or 1)},
            "vram_plan": {"level": "err", "summary": "当前 ROCm 引擎不支持独立视频超分（需要声明 video_upscale 的 RelayVSR 或 SeedVR2 独立超分能力）；CUDA 版超分不受影响。"},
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
    base_raw, up_mods = _rocm_split_upscaler_modifiers(raw_up)
    base_low = base_raw.lower()
    seed_probe = _rocm_match_seedvr2_record(scan, base_raw)
    is_seedvr2 = bool(
        seed_probe is not None
        or "seedvr2" in base_low
        or "seedvr2" in raw_up.replace("\\", "/").lower()
    )
    if is_seedvr2:
        return _compile_rocm_seedvr2_upscale(
            req, cfg, doc, vu, scan, raw_up, base_raw, up_mods, conflicts,
            out_path_str=out_path_str, is_preview=is_preview,
        )
    routed_in_raw = str(req.input_path or "").strip()
    routed_ext = _rocm_relayvsr_image_input_ext(routed_in_raw)
    if routed_ext and not _is_video_path(routed_in_raw):
        return _compile_rocm_relayvsr_image_upscale(
            req, cfg, doc, vu, scan, raw_up, base_raw, up_mods, conflicts,
            out_path_str=out_path_str, is_preview=is_preview,
        )
    if not _rocm_relay_upscale_supported(vu):
        require(False, "rocm_video_upscale_engine",
                "当前 ROCm 引擎未声明 RelayVSR 独立视频超分能力（video_upscale.models 需包含 relayvsr）；可改用 SeedVR2 3B 或更新引擎。")
        return _rocm_upscale_failure_plan(conflicts, doc, family="relayvsr")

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
            if _rocm_seedvr2_image_input_ext(in_raw):
                require(False, "rocm_video_upscale_input",
                        "ROCm RelayVSR 独立超分仅支持视频输入（MP4 / MOV / MKV / WEBM / AVI），不支持图片；图片超分请改用 SeedVR2 3B 或 CUDA 版超分。")
            else:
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
    if conflicts and _rocm_seedvr2_image_input_ext(in_raw):
        # RelayVSR never supports still images: never emit an executable argv.
        cmd = []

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


_ROCM_INPAINT_MASK_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
_ROCM_INPAINT_MASK_FORMATS = ("png", "jpg", "jpeg", "webp", "video")
_ROCM_INPAINT_AUDIO_MODES = ("auto", "canvas", "forced", "generate", "none")
_ROCM_INPAINT_FACEFIX_MIN_MP = 0.26
_ROCM_INPAINT_FACEFIX_SPATIAL_MULTIPLE = 32


def _rocm_inpaint_grid_frames(delivered: int) -> int:
    """Internal H3 sampling grid G = 5 + 17k covering the delivered frame count N."""
    n = int(delivered or 0)
    if n <= 0:
        return 0
    if n <= 5:
        return 5
    return 5 + 17 * ((n - 5 + 16) // 17)


def _same_rocm_media_path(a: str, b: str) -> bool:
    left, right = str(a or "").strip(), str(b or "").strip()
    if not left or not right:
        return False
    try:
        return Path(left).resolve() == Path(right).resolve()
    except OSError:
        return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


def _compile_rocm_video_inpaint(req: 'VideoGenReq', cfg: dict[str, Any], doc: dict[str, Any],
                                output: str, prompt: str, negative: str, preview: bool) -> dict[str, Any]:
    """ROCm Video Inpaint compiler for `tela render --canvas VIDEO --mask ... -o NEW.mp4`.

    The native gfx1100 route accepts a strict whitelist: no LoRA/preset/step-cache,
    Euler only, no extra refs/first-frame/last-frame/knots, and diff-diffusion
    limited to auto/off. FaceFix (`--facefix`) is allowed only when the engine
    declares `capabilities.video_inpaint_facefix=true` and an explicit mask is
    supplied; it uses the engine's fixed 0.26MP render rule and never forwards
    `--megapixels`. Conflicts are reported readably and offending options are
    never forwarded to the engine.
    """
    conflicts: list[dict[str, Any]] = []

    def require(ok: Any, cid: str, detail: str) -> bool:
        if not ok:
            _add_conflict(conflicts, cid=cid, layer="L0", severity="error", hard=True, message=detail)
        return bool(ok)

    def info(cid: str, detail: str) -> None:
        _add_conflict(conflicts, cid=cid, layer="L3", severity="info", hard=False, message=detail)

    facefix_requested = bool(getattr(req, 'facefix', False))
    raw_caps = doc.get("capabilities") if isinstance(doc, dict) else None
    caps_dict = raw_caps if isinstance(raw_caps, dict) else {}
    arch = _rocm_video_inpaint_arch(doc.get("gpu_arch") if isinstance(doc, dict) else "")
    caps = _rocm_video_inpaint_capability(doc)
    if caps is None:
        message = _rocm_video_inpaint_reason(doc)
        require(False, "rocm_video_inpaint_missing", message)
        if facefix_requested:
            if caps_dict.get("video_inpaint") is True and arch != "gfx1100":
                require(False, "rocm_inpaint_facefix",
                        f"视频局部重绘 FaceFix 仅支持 gfx1100 ROCm 引擎（当前架构：{arch or '未知'}）。")
            else:
                require(False, "rocm_inpaint_facefix",
                        "当前 ROCm 引擎未声明视频局部重绘 FaceFix 能力（video_inpaint_facefix），请更新 gfx1100 引擎或关闭局部精修。")
        return {
            "ok": False,
            "cmd": [],
            "cmd_display": "",
            "effective": {
                "video_submode": "inpaint",
                "rocm_video_inpaint": True,
                "device_validated": False,
                "size": "",
                "frames": 0,
                "padded_frames": 0,
                "gpu_device": int(doc.get("gpu_device") or 0),
                "gpu_count": int(doc.get("gpu_count") or 1),
            },
            "vram_plan": {"level": "err", "summary": message},
            "conflicts": conflicts,
            "model_conflicts": [],
            "has_errors": True,
            "has_hard_errors": True,
            "has_warnings": False,
        }

    require(doc.get("hip_device_ok") is not False, "rocm_device_missing", "未找到所选 HIP 设备。")

    facefix_supported = _rocm_video_inpaint_facefix_supported(caps_dict, arch)
    facefix_contract = _rocm_video_inpaint_facefix_contract(caps_dict)
    if facefix_requested:
        require(facefix_supported, "rocm_inpaint_facefix",
                "当前 ROCm 引擎未声明视频局部重绘 FaceFix 能力（video_inpaint_facefix），请更新 gfx1100 引擎或关闭局部精修。")
    stray_inputs = []
    if str(req.ref_image or "").strip():
        stray_inputs.append("ref_image")
    if req.ref_items:
        stray_inputs.append("ref_items")
    if str(req.first_frame or "").strip():
        stray_inputs.append("first_frame")
    if str(req.last_frame or "").strip():
        stray_inputs.append("last_frame")
    if req.shots:
        stray_inputs.append("shots")
    if req.refmods:
        stray_inputs.append("RefMod")
    if str(req.control_media or "").strip():
        stray_inputs.append("control_media")
    if str(req.dub_video or "").strip():
        stray_inputs.append("dub_video")
    if str(req.extend_clip or "").strip():
        stray_inputs.append("extend_clip")
    require(not stray_inputs, "rocm_inpaint_inputs",
            f"当前 ROCm 视频局部重绘仅接受底板视频与遮罩，请移除其他输入：{', '.join(stray_inputs)}。")
    lora_raw = str(req.lora or "").strip().lower()
    require(lora_raw in ("", "auto", "none"), "rocm_inpaint_lora",
            "当前 ROCm 视频局部重绘不支持 LoRA 加速，请使用原生采样。")
    require(str(req.lora2 or "").strip().lower() in ("", "none") and not req.extra_loras,
            "rocm_inpaint_lora", "当前 ROCm 视频局部重绘仅支持单个模型，请移除第二个 LoRA 或额外 LoRA。")
    require(str(req.dwd_adapter or "").strip().lower() in ("", "none") and not req.dials
            and str(req.controlnet or "off").strip().lower() in ("", "off", "none"),
            "rocm_inpaint_adapter", "当前 ROCm 视频局部重绘不支持适配器、控制模型或 Dial。")
    require(not str(req.rocm_video_preset or "").strip() and not req.rocm_lightx_sol
            and not req.rocm_vae_ck and not req.rocm_lora_wmma,
            "rocm_inpaint_preset",
            "视频局部重绘仅支持默认 Euler 采样，不支持快速预设或 SOL、VAE、WMMA 加速开关。")
    require(str(req.step_cache or "off").strip().lower() in ("", "off")
            and req.step_cache_thresh is None and req.step_cache_alpha is None,
            "rocm_inpaint_step_cache",
            "视频局部重绘要求关闭步间缓存（--step-cache off），且不设置阈值或预测系数。")
    sampler_raw = str(req.sampler or "").strip().lower()
    require(sampler_raw in ("", "auto", "euler"), "rocm_inpaint_sampler",
            "视频局部重绘仅支持 Euler 采样器（auto、euler），不支持 LCM 等其他采样器。")
    require(not str(req.knots or "").strip(), "rocm_inpaint_knots",
            "视频局部重绘使用 --steps 与 --shift 控制采样，不支持自定义 Sigmas（--knots）。")
    extra_raw = str(req.extra_args or "").strip()
    extra_tokens = (parse_extra_cli_args(extra_raw) or extra_raw.split()) if extra_raw else []
    if extra_raw:
        require(False, "rocm_inpaint_extra",
                f"ROCm 视频局部重绘不支持附加 CLI 参数（{' '.join(extra_tokens)}）；不兼容参数不会传给引擎。")
    if facefix_requested:
        explicit_mp = getattr(req, "megapixels", "")
        explicit_mp_text = str(explicit_mp).strip() if explicit_mp is not None else ""
        if explicit_mp_text or any(t.lower() == "--megapixels" or t.lower().startswith("--megapixels=")
                                   for t in extra_tokens):
            require(False, "rocm_inpaint_facefix_megapixels",
                    "ROCm 视频局部重绘 FaceFix 不支持显式 megapixels（引擎固定按 0.26MP 最小重绘网格渲染），请移除该参数。")
    require(str(req.spark_mode or "auto").strip().lower() in ("", "auto", "off")
            and req.spark_tau is None and req.spark_warmup is None and req.spark_min_rows is None,
            "rocm_inpaint_spark", "当前 ROCm 视频局部重绘不支持 Spark 参数，请保持关闭或自动。")
    require(str(req.window_mode or "auto").strip().lower() in ("", "auto", "off"),
            "rocm_inpaint_window", "当前 ROCm 视频局部重绘不支持手动分窗参数，请保持自动或关闭。")
    require(str(req.dit_quant or "auto").strip().lower() in ("", "auto", "w4a8", "int4")
            and str(req.vae_dec_quant or "auto").strip().lower() in ("", "auto", "int8")
            and str(req.cuda_graph or "auto").strip().lower() in ("", "auto", "off")
            and _normalize_text_quant(cfg.get("text_quant") or "auto") in ("auto", "int8"),
            "rocm_inpaint_precision", "请选择分组 INT4 底座、INT8 文本塔与 INT8 视频 VAE。")
    require(req.gpu_limit in (None, 0), "rocm_inpaint_gpu_limit",
            "ROCm 视频局部重绘不支持 --gpu-limit，请关闭 GPU 占用上限。")
    require(str(req.upscaler or "off").strip().lower() in ("", "off", "none"),
            "rocm_inpaint_post", "当前 ROCm 视频局部重绘不支持串联超分。")
    require(str(req.latent_upscaler or "off").strip().lower() in ("", "off", "none"),
            "rocm_inpaint_post", "当前 ROCm 视频局部重绘不支持潜空间二采。")
    require(not str(req.guidance or "").strip() and not str(req.slg or "").strip(),
            "rocm_inpaint_guidance", "当前 ROCm 视频局部重绘不支持 Guidance 或 SLG。")
    require(str(req.refiner_residency or "auto").strip().lower() in ("", "auto"),
            "rocm_inpaint_refiner", "当前 ROCm 视频局部重绘不支持专家精修驻留设置。")
    require(str(req.ref_cache or "off").strip().lower() in ("", "off")
            and str(req.vae_enc_quant or "auto").strip().lower() in ("", "auto")
            and str(req.ref_vlm_drop or "auto").strip().lower() in ("", "auto")
            and str(req.color_match or "off").strip().lower() in ("", "off", "none"),
            "rocm_inpaint_extra_options", "当前 ROCm 视频局部重绘不支持参考缓存、VAE 编码精度、参考丢弃或颜色匹配选项。")

    # Canvas video.
    canvas_p = str(req.canvas_path or "").strip()
    canvas_arg = canvas_p
    canvas_valid = True
    if not canvas_p or (preview and canvas_p == "<canvas_video>"):
        if not preview:
            canvas_valid = require(False, "rocm_inpaint_canvas_missing",
                                   "视频局部重绘必须上传原视频底板 (--canvas)。")
        canvas_arg = "<canvas_video>"
    elif canvas_p.startswith("--") or not _is_video_path(canvas_p):
        canvas_valid = require(False, "rocm_inpaint_canvas_type",
                               "视频局部重绘的底板必须是视频文件（图片请使用静帧局部重绘）。")
    elif not preview and not Path(canvas_p).is_file():
        canvas_valid = require(False, "rocm_inpaint_canvas_not_found", f"找不到底板视频文件：{canvas_p}")

    canvas_probed = False
    canvas_has_audio = True
    canvas_audio_channels = 0
    canvas_times_checked = False
    canvas_video_start: float | None = None
    canvas_audio_start: float | None = None
    canvas_frames = 0
    if canvas_valid and canvas_p and canvas_p != "<canvas_video>" and Path(canvas_p).is_file():
        try:
            canvas_meta = app_attr("probe_media_file", _probe_media_file)(Path(canvas_p))
        except Exception:
            canvas_meta = {}
        if canvas_meta.get("probed"):
            canvas_probed = True
            canvas_has_audio = bool(canvas_meta.get("has_audio"))
            canvas_audio_channels = int(canvas_meta.get("audio_channels") or 0)
            canvas_times_checked = bool(canvas_meta.get("stream_timestamps_checked"))
            canvas_video_start = canvas_meta.get("video_start")
            canvas_audio_start = canvas_meta.get("audio_start")
            dur = float(canvas_meta.get("video_duration") or canvas_meta.get("duration") or 0.0)
            fps = float(canvas_meta.get("fps") or 0.0)
            nb_frames = int(canvas_meta.get("nb_frames") or 0)
            if nb_frames > 0 and abs(fps - 24.0) < 0.01:
                canvas_frames = nb_frames
            elif dur > 0:
                canvas_frames = int(round(dur * 24.0))
            else:
                canvas_frames = nb_frames

    # Mask + modifiers.
    mask_p = str(req.mask_path or "").strip()
    mask_spec = ""
    mask_is_video = False
    facefix_mask_off = mask_p.lower() in ("off", "none")
    if facefix_requested and (not mask_p or facefix_mask_off):
        require(False, "rocm_inpaint_facefix_mask",
                "启用 FaceFix 局部精修必须上传显式黑白遮罩 (--mask)，不支持空遮罩或 --mask off/none。")
    declared_formats = caps.get("video_inpaint_mask_formats")
    allowed_formats = ([str(x).strip().lower() for x in declared_formats if isinstance(x, str) and x.strip()]
                       if isinstance(declared_formats, list) and declared_formats else list(_ROCM_INPAINT_MASK_FORMATS))
    if mask_p and not (facefix_requested and facefix_mask_off):
        low_mask = mask_p.lower()
        if mask_p.startswith("--"):
            require(False, "rocm_inpaint_mask", "遮罩路径不能以 -- 开头。")
        elif low_mask.endswith(_ROCM_INPAINT_MASK_IMAGE_EXTS):
            ext = Path(mask_p).suffix.lower().lstrip(".")
            fmt_ok = ext in allowed_formats or (ext == "jpeg" and "jpg" in allowed_formats) or (ext == "jpg" and "jpeg" in allowed_formats)
            require(fmt_ok, "rocm_inpaint_mask_format",
                    f"当前 ROCm 引擎不支持该遮罩图片格式 .{ext}；仅支持 PNG、JPEG、WebP。")
            require(preview or Path(mask_p).is_file(), "rocm_inpaint_mask_not_found", f"找不到遮罩文件：{mask_p}")
            mask_spec = mask_p
        elif _is_video_path(mask_p):
            require("video" in allowed_formats, "rocm_inpaint_mask_format",
                    "当前 ROCm 引擎未声明视频遮罩支持。")
            require(preview or Path(mask_p).is_file(), "rocm_inpaint_mask_not_found", f"找不到遮罩视频文件：{mask_p}")
            mask_spec = mask_p
            mask_is_video = True
        else:
            require(False, "rocm_inpaint_mask_format",
                    "遮罩仅支持 PNG、JPEG、WebP 图片或视频文件（BMP 未启用）。")
    raw_grow, raw_feather = req.mask_grow, req.mask_feather
    try:
        grow_val = int(raw_grow if raw_grow is not None else 0)
        feather_val = int(raw_feather if raw_feather is not None else 0)
        radius_ok = (not isinstance(raw_grow, bool) and not isinstance(raw_feather, bool)
                     and float(raw_grow if raw_grow is not None else 0) == grow_val
                     and float(raw_feather if raw_feather is not None else 0) == feather_val
                     and 0 <= grow_val <= 512 and 0 <= feather_val <= 512)
    except (TypeError, ValueError):
        grow_val, feather_val, radius_ok = 0, 0, False
    require(radius_ok, "rocm_inpaint_mask_radius", "遮罩膨胀与羽化半径需在 0–512 像素之间。")
    safe_grow = grow_val if radius_ok else 0
    safe_feather = feather_val if radius_ok else 0
    if mask_spec:
        mask_spec = _build_mask_cli_spec(mask_spec, invert=bool(req.mask_invert),
                                         grow=safe_grow, feather=safe_feather)

    # Differential diffusion: only auto/off; soft masks reject auto.
    dd_raw = str(req.diff_diffusion if req.diff_diffusion is not None else "auto").strip().lower() or "auto"
    allowed_dd_raw = caps.get("video_inpaint_diff_diffusion")
    allowed_dd = ([str(x).strip().lower() for x in allowed_dd_raw if isinstance(x, str) and x.strip()]
                  if isinstance(allowed_dd_raw, list) and allowed_dd_raw else ["auto", "off"])
    soft_known = bool(mask_spec and (safe_grow > 0 or safe_feather > 0 or mask_is_video))
    if dd_raw == "on":
        require(False, "rocm_inpaint_diff",
                "ROCm 视频局部重绘不支持 --diff-diffusion on（未实现逐行 timestep 调制），请使用 auto 或 off。")
    elif dd_raw not in ("auto", "off"):
        require(False, "rocm_inpaint_diff", "差分扩散仅支持 auto 或 off。")
    elif dd_raw not in allowed_dd:
        require(False, "rocm_inpaint_diff", f"当前 ROCm 引擎不支持差分扩散模式 {dd_raw}。")
    elif dd_raw == "auto" and soft_known:
        require(False, "rocm_inpaint_diff_soft",
                "当前遮罩含膨胀、羽化或为视频遮罩（软遮罩），引擎不接受 --diff-diffusion auto，请显式选择 off。")
    if dd_raw == "on" or dd_raw not in ("auto", "off"):
        diff_emit = "off"
    elif dd_raw == "auto" and mask_spec:
        diff_emit = "off"
    else:
        diff_emit = dd_raw

    # Audio mode.
    raw_audio = str(req.audio_mode if req.audio_mode is not None else "generate").strip().lower() or "generate"
    allowed_audio_raw = caps.get("video_inpaint_audio")
    allowed_audio = ([str(x).strip().lower() for x in allowed_audio_raw if isinstance(x, str) and x.strip()]
                     if isinstance(allowed_audio_raw, list) and allowed_audio_raw else list(_ROCM_INPAINT_AUDIO_MODES))
    audio_file = str(req.audio_file or "").strip()
    audio_arg = "generate"
    if raw_audio in ("custom_file", "file") or audio_file:
        if audio_file and canvas_p and _same_rocm_media_path(audio_file, canvas_p):
            audio_arg = "canvas"
        else:
            require(False, "rocm_inpaint_audio_external",
                    "视频局部重绘不支持外部音轨文件；请使用 auto、canvas 或 forced 保留底板原声，或使用 generate、none。")
            audio_arg = "generate"
    elif raw_audio not in allowed_audio or raw_audio not in _ROCM_INPAINT_AUDIO_MODES:
        require(False, "rocm_inpaint_audio_mode",
                f"当前 ROCm 引擎不支持音频模式 {raw_audio}；可用：auto、canvas、forced、generate、none。")
        audio_arg = "generate"
    else:
        audio_arg = raw_audio
    if audio_arg in ("auto", "canvas", "forced") and canvas_probed:
        if not canvas_has_audio:
            require(False, "rocm_inpaint_audio_canvas",
                    f"底板视频没有音轨，不能使用 --audio {audio_arg}；请改用 generate 或 none。")
        else:
            if canvas_times_checked and canvas_audio_channels not in (1, 2):
                require(False, "rocm_inpaint_audio_channels",
                        "底板音轨需为单声道或双声道，不能锁定当前音轨；请改用 generate 或 none。")
            if canvas_times_checked:
                vs_ok = isinstance(canvas_video_start, (int, float)) and math.isfinite(float(canvas_video_start))
                as_ok = isinstance(canvas_audio_start, (int, float)) and math.isfinite(float(canvas_audio_start))
                if not (vs_ok and as_ok) or abs(float(canvas_video_start) - float(canvas_audio_start)) > 0.001:
                    require(False, "rocm_inpaint_audio_sync",
                            "底板视频与音轨起点相差超过 1 毫秒或缺少时间戳，不能锁定原声；请改用 generate 或 none。")

    # Sampling + format options.
    try:
        steps_in = int(req.steps or 0)
    except (TypeError, ValueError):
        steps_in = -1
    if steps_in == 0:
        steps = 25
    else:
        require(1 <= steps_in <= 1000, "rocm_inpaint_steps", "步数须为 1–1000 或自动。")
        steps = steps_in if 1 <= steps_in <= 1000 else 25
    try:
        cfg_raw = float(req.cfg if req.cfg is not None else 1.0)
    except (TypeError, ValueError):
        cfg_raw = float("nan")
    cfg_ok = math.isfinite(cfg_raw) and cfg_raw >= 1
    neg_text = str(req.prompt_neg or "").strip()
    require(cfg_ok and ((cfg_raw > 1) == bool(neg_text)), "rocm_inpaint_cfg",
            "CFG 须为不小于 1 的有限数值；CFG 大于 1 时必须填写负向提示词，CFG 为 1 时请留空。")
    cfg_val = cfg_raw if cfg_ok else 1.0
    shift_raw = str(req.shift or "").strip() or "6/3"
    try:
        sv, sa = map(float, shift_raw.split("/"))
        shift_ok = all(math.isfinite(v) and v > 0 for v in (sv, sa))
    except ValueError:
        shift_ok = False
    require(shift_ok, "rocm_inpaint_shift", "请填写两项正数偏移，例如 6/3。")
    shift_val = shift_raw if shift_ok else "6/3"
    try:
        denoise_val = float(req.denoise if req.denoise is not None else 1.0)
    except (TypeError, ValueError):
        denoise_val = float("nan")
    denoise_ok = math.isfinite(denoise_val) and 0.0 < denoise_val <= 1.0
    require(denoise_ok, "rocm_inpaint_denoise", "重绘强度 denoise 需为 (0, 1] 之间的有限数值。")
    if not denoise_ok:
        denoise_val = 1.0
    seed_raw = req.seed if req.seed is not None else -1
    try:
        seed_val = int(seed_raw)
        seed_ok = (not isinstance(seed_raw, bool) and float(seed_raw) == seed_val
                   and (seed_val == -1 or 0 <= seed_val <= (1 << 64) - 1))
    except (TypeError, ValueError):
        seed_val, seed_ok = -1, False
    require(seed_ok, "rocm_inpaint_seed", "随机种子需为 -1 或非负整数。")
    if not seed_ok:
        seed_val = -1
    crf_raw = req.crf if req.crf is not None else 16
    try:
        crf_val = int(crf_raw)
        crf_ok = (not isinstance(crf_raw, bool) and float(crf_raw) == crf_val and 0 <= crf_val <= 51)
    except (TypeError, ValueError):
        crf_val, crf_ok = 16, False
    require(crf_ok, "rocm_inpaint_format", "CRF 需为 0–51 的整数。")
    if not crf_ok:
        crf_val = 16
    pix = str(req.pix_fmt or "yuv420p").strip().lower() or "yuv420p"
    require(pix in ("yuv420p", "yuv444p"), "rocm_inpaint_format", "像素格式仅支持 yuv420p 或 yuv444p。")
    if pix not in ("yuv420p", "yuv444p"):
        pix = "yuv420p"
    attn_raw = str(req.attn_quant or "auto").strip().lower() or "auto"
    allowed_attn = ["auto", "bf16", "bf16-wmma"]
    advertised_attn = caps.get("video_attention")
    if isinstance(advertised_attn, list):
        for mode in advertised_attn:
            if isinstance(mode, str) and mode in ("bf16", "bf16-wmma", "int8", "ck-int8", "ck-int8-tiled", "ck-sol", "ck-sol-tiled"):
                if mode not in allowed_attn:
                    allowed_attn.append(mode)
    require(attn_raw in allowed_attn, "rocm_inpaint_attention",
            f"当前 ROCm 视频局部重绘不支持注意力模式 {attn_raw}。")
    attn_quant = attn_raw if attn_raw in allowed_attn else "auto"

    # Delivered frames N (explicit) and internal grid G = 5 + 17k.
    try:
        requested = _rocm_video_frames(req.seconds)
    except ValueError as exc:
        require(False, "rocm_inpaint_seconds", str(exc))
        requested = 0
    delivered = requested if requested > 0 else 24
    if canvas_valid and canvas_probed:
        if canvas_frames >= 2:
            if requested > canvas_frames:
                delivered = canvas_frames
                info("rocm_inpaint_frames_clamped",
                     f"底板约 {canvas_frames} 帧（{canvas_frames / 24.0:.1f}s），本次交付按底板长度 {canvas_frames} 帧执行。")
            else:
                delivered = requested or canvas_frames
        elif canvas_frames > 0:
            require(False, "rocm_inpaint_canvas_frames", "底板视频至少需要 2 帧。")
    if delivered < 2:
        require(False, "rocm_inpaint_frames", "视频局部重绘至少需要交付 2 帧。")
        delivered = max(2, delivered)
    grid = _rocm_inpaint_grid_frames(delivered)

    if str(req.size or "").strip():
        require(bool(_parse_custom_size(req.size, min_side=256, max_side=2560)),
                "rocm_inpaint_size", "自定义尺寸需填写宽和高（如 512x512）。")
    size = _rocm_output_size(req)
    try:
        w, h = (int(x) for x in size.split("x"))
        size_ok = w % 32 == 0 and h % 32 == 0 and 64 <= w <= 4096 and 64 <= h <= 4096
    except (ValueError, AttributeError):
        w, h, size_ok = 0, 0, False
    require(size_ok, "rocm_inpaint_size",
            "视频局部重绘输出尺寸每边需为 64–4096 且为 32 的倍数。")
    if size_ok:
        rows = ((grid - 5) // 17 * 5 + 2) * (w // 32) * (h // 32) + 2 * ((grid * 5 + 1) // 3)
        require(rows <= 65023, "rocm_inpaint_capacity",
                "视频序列超过当前引擎容量，请降低尺寸或底板帧数。")
        audio_ticks = (grid * 40 + 12) // 24
        require(audio_ticks <= 15872, "rocm_inpaint_capacity",
                "底板帧数超过当前引擎音频编码容量，请缩短底板时长。")

    require(preview or str(req.prompt or "").strip(), "rocm_inpaint_prompt", "请输入视频局部重绘提示词。")
    prompt_val = str(prompt if prompt is not None else "")
    require(not prompt_val.startswith("--"), "rocm_inpaint_prompt", "提示词不能以 -- 开头。")

    # Output path.
    out_raw = str(output or "").strip()
    out_arg = out_raw or ("outputs/videos/preview.mp4" if preview else "outputs/videos/output.mp4")
    if out_arg.startswith("--") or Path(out_arg).suffix.lower() != ".mp4":
        require(False, "rocm_inpaint_output", "视频局部重绘输出必须为新的 .mp4 文件。")
    if canvas_p and _same_rocm_media_path(out_arg, canvas_p):
        require(False, "rocm_inpaint_output", "输出路径不能与底板视频相同。")
    elif Path(out_arg).is_file():
        require(False, "rocm_inpaint_output", "输出文件已存在；引擎不会覆盖已有视频，请更换输出文件名。")

    models = str(cfg.get("models_dir") or "")
    extra_roots = app_attr("_fallback_model_roots", _fallback_model_roots)(cfg, doc)
    scan = app_attr("scan_models_directory", _scan_models_directory)(
        Path(models) if models else None,
        gpu_cc=0,
        extra_roots=extra_roots,
        tela_version=str(doc.get("tela_version") or ""),
    )

    def spec(item: dict[str, Any]) -> str:
        return str(item.get("abs_path") or item.get("matched_file") or item.get("filename") or "auto")

    def select(name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
        if name in ("", "auto"):
            return records[0] if records else {}
        return next((r for r in records if name in (r.get("filename"), r.get("abs_path"))), {})

    video_dits = _rocm_video_dits(scan)
    ckpt_name = str(req.checkpoint or "").strip()
    if ckpt_name in ("", "auto"):
        dit = (next((d for d in video_dits if d.get("role") == "fl2va"), None)
               or next((d for d in video_dits if d.get("role") == "ref2va"), None) or {})
    else:
        dit = select(ckpt_name, video_dits)
    te = select(str(req.text_encoder or "").strip(),
                [x for x in scan.get("available_text_encoders", []) if x.get("precision") == "int8"])
    catalog = {c.get("id"): c for c in scan.get("catalog", []) if c.get("installed")}
    audio_vae = catalog.get("audio_vae_fp32", {})
    require(bool(dit), "rocm_inpaint_dit",
            "视频局部重绘需要已安装的 FL2VA 或 Ref2VA 分组 INT4 视频底座。")
    require(bool(te), "rocm_inpaint_text", "需要已安装的 Qwen3-VL INT8 文本编码器。")
    require("video_vae_int8" in catalog, "rocm_inpaint_vae", "需要 INT8 ConvRot 视频 VAE。")
    if audio_arg != "none":
        require("audio_vae_fp32" in catalog, "rocm_inpaint_audio_vae",
                "有声视频局部重绘需要 FP32 音频 VAE。")
    tokenizer = _resolve_rocm_tokenizer(models, scan, extra_roots)
    require(bool(tokenizer), "rocm_video_inpaint_tokenizer",
            "视频局部重绘需要已安装的 Qwen2.5 tokenizer 目录（需含 vocab.json 与 merges.txt，可放在 models/text_encoders/qwen25_tokenizer 或设置 TELA_TOKENIZER）。")

    ffmpeg = app_attr("find_tool", _find_tool)("ffmpeg")
    ffprobe = app_attr("find_tool", _find_tool)("ffprobe")
    require(bool(ffmpeg), "rocm_inpaint_ffmpeg", "请安装包含 libx264 与 AAC 的 FFmpeg。")
    require(bool(ffprobe), "rocm_inpaint_ffprobe", "需要 ffprobe 读取底板与遮罩视频。")

    policy = cfg.get("vram_policy", "auto")
    mode = cfg.get("vram_budget_mode", "recommended")
    vram_budget = ""
    if mode == "custom" and cfg.get("vram_budget_custom_gb"):
        vram_budget = _format_vram_budget_gb(float(cfg["vram_budget_custom_gb"]))
    elif mode == "low" or policy == "low_vram":
        vram_budget = compute_vram_budget_presets(float(doc.get("vram_total_gb") or 0))["low_flag"]
    ram_flags = compute_ram_budget_flags(cfg, spill_dir_supported=False)

    device_validated = caps.get("video_inpaint_device_validated") is True
    facefix_emit = bool(facefix_requested and facefix_supported and mask_spec)
    cmd: list[str] = [str(_tela_exe()), "render", *app_attr("_device_cli_flags", _device_cli_flags)(doc, cfg)]
    if models:
        cmd += ["--models", models]
    cmd += ["--checkpoint", spec(dit), "--text-encoder", spec(te),
            "--video-vae", spec(catalog.get("video_vae_int8", {}))]
    if audio_arg != "none":
        cmd += ["--audio-vae", spec(audio_vae)]
    if tokenizer:
        cmd += ["--tokenizer", tokenizer]
    cmd += ["--canvas", canvas_arg or "<canvas_video>"]
    if mask_spec:
        cmd += ["--mask", mask_spec]
    if facefix_emit:
        cmd += ["--facefix"]
    cmd += ["--denoise", f"{denoise_val:g}", "--diff-diffusion", diff_emit,
            "--audio", audio_arg, "--prompt", prompt_val, "--size", size,
            "--frames", str(delivered), "--steps", str(steps), "--shift", shift_val,
            "--cfg", f"{cfg_val:g}", "--seed", str(seed_val), "--sampler", "euler",
            "--crf", str(crf_val), "--pix-fmt", pix,
            "--ffmpeg", str(ffmpeg or "ffmpeg"), "--ffprobe", str(ffprobe or "ffprobe")]
    if cfg_val > 1:
        cmd += ["--prompt-neg", negative or "@negative.txt"]
    if attn_quant not in ("auto", ""):
        cmd += ["--quant", f"attn={attn_quant}"]
    if caps.get("video_preview"):
        cmd += ["--preview", "on"]
    if vram_budget:
        cmd += ["--vram-budget", vram_budget]
    cmd += ram_flags
    cmd += ["-o", out_arg]

    summary = (f"ROCm · 视频局部重绘 · {delivered} 帧交付（采样网格 {grid} 帧） · Euler {steps} 步"
               f" · 音频 {audio_arg}" + ("" if device_validated else " · 设备能力声明，尚未实机验证"))
    if facefix_requested:
        summary += (" · FaceFix 局部精修（固定 0.26MP 最小重绘网格"
                    + ("" if facefix_contract["device_validated"] else "，尚未实机验证") + "）")
    eff = {
        "checkpoint": str(dit.get("filename") or "auto"),
        "ckpt_role": str(dit.get("role") or ""),
        "ckpt_precision": "int4",
        "lora": "none",
        "lora_mode": "none",
        "lora_strength": None,
        "attn_quant": attn_quant if attn_quant != "auto" else caps.get("video_attention_default", "bf16"),
        "video_submode": "inpaint",
        "rocm_workflow": "Video Inpaint",
        "rocm_video_inpaint": True,
        "device_validated": device_validated,
        "video_inpaint_device_validated": device_validated,
        "size": size,
        "frames": delivered,
        "padded_frames": grid,
        "requested_frames": requested,
        "steps": steps,
        "step_desc": f"{steps}步",
        "sampler": "euler",
        "knots": "",
        "audio_arg": audio_arg,
        "diff_diffusion": diff_emit,
        "denoise": denoise_val,
        "mask": mask_spec,
        "mask_invert": bool(req.mask_invert),
        "mask_grow": safe_grow,
        "mask_feather": safe_feather,
        "cfg": cfg_val,
        "shift": shift_val,
        "crf": crf_val,
        "pix_fmt": pix,
        "step_cache": "off",
        "step_cache_thresh": None,
        "step_cache_alpha": None,
        "rocm_video_preset": "",
        "rocm_lightx_sol": False,
        "rocm_vae_ck": False,
        "rocm_lora_wmma": False,
        "upscaler": "",
        "upscaler_family": "",
        "latent_upscaler": "",
        "latent_upscaler_scale": 1.0,
        "controlnet": "",
        "dials": [],
        "use_window": False,
        "window_frames": 0,
        "window_overlap": 0,
        "vram_budget": vram_budget,
        "gpu_device": int(doc.get("gpu_device") or 0),
        "gpu_count": int(doc.get("gpu_count") or 1),
        "visual_inputs": 0,
        "reference_videos": 0,
    }
    if facefix_requested:
        eff.update({
            "video_inpaint": True,
            "canvas": canvas_arg or "<canvas_video>",
            "audio": audio_arg,
            "facefix": True,
            "facefix_min_mp": facefix_contract["min_mp"],
            "facefix_spatial_multiple": facefix_contract["spatial_multiple"],
            "facefix_explicit_megapixels": False,
            "facefix_device_validated": facefix_contract["device_validated"],
        })
    error_conflicts = [c for c in conflicts if c.get("severity") == "error"]
    blocked = bool(error_conflicts)
    return {
        "ok": not blocked,
        "cmd": [] if blocked else cmd,
        "cmd_display": "" if blocked else _format_cmd_display(cmd),
        "effective": eff,
        "vram_plan": {
            "level": "err" if error_conflicts else "ok",
            "summary": summary,
            "vram_total_gb": float(doc.get("vram_total_gb") or 0.0),
            "vram_free_gb": float(doc.get("vram_free_gb") or 0.0),
            "vram_budget": vram_budget,
            "commit_tight": False,
            "use_window": False,
        },
        "conflicts": conflicts,
        "model_conflicts": [],
        "has_errors": bool(error_conflicts),
        "has_hard_errors": any(c.get("hard") for c in error_conflicts),
        "has_warnings": any(c.get("severity") == "warn" for c in conflicts),
    }


def _compile_rocm_dub(req: 'VideoGenReq', cfg: dict[str, Any], doc: dict[str, Any],
                      output: str, prompt: str, negative: str, preview: bool) -> dict[str, Any]:
    """ROCm lossless video dub (`tela render --dub VIDEO ... --audio generate -o NEW.mp4`).

    The source video stream is copied verbatim (`-c:v copy`) by the engine while
    a new audio latent is sampled and encoded as AAC. Every parameter outside
    that narrow contract is rejected with a readable conflict instead of being
    forwarded or silently dropped.
    """
    conflicts: list[dict[str, Any]] = []

    def require(ok: Any, cid: str, detail: str) -> None:
        if not ok:
            _add_conflict(conflicts, cid=cid, layer='L0', severity='error', hard=True, message=detail)

    caps = doc.get('capabilities') or {}
    dub_cap = _rocm_video_dub_capability(doc)
    arch = dub_cap["gpu_arch"]
    validated = bool(dub_cap["device_validated"])
    require(dub_cap["declared"], 'rocm_dub_capability',
            '当前 ROCm 引擎不支持视频无损配音（--dub），请更新声明 capabilities.video_dub=true 的 gfx1100 ROCm 引擎。')
    require(arch == 'gfx1100', 'rocm_dub_device',
            f'ROCm 视频无损配音仅支持 gfx1100（RX 7900 系列），当前设备：{arch or "未知"}。')
    require(doc.get('hip_device_ok') is not False, 'rocm_device_missing', '未找到所选 HIP 设备。')
    if not dub_cap["declared"] or arch != 'gfx1100':
        detail = '；'.join(c['message'] for c in conflicts)
        return {
            'ok': False, 'cmd': [], 'cmd_display': '',
            'effective': {'video_submode': 'dub', 'rocm_workflow': _ROCM_DUB_WORKFLOW,
                          'video_dub_device_validated': validated},
            'vram_plan': {'level': 'err', 'summary': detail, 'vram_budget': ''},
            'conflicts': conflicts, 'model_conflicts': [],
            'has_errors': True, 'has_hard_errors': True, 'has_warnings': False,
        }

    submode = (getattr(req, 'video_submode', '') or 'standard').strip().lower()
    dub_raw = (getattr(req, 'dub_video', '') or '').strip()
    source_placeholder = dub_raw == '<dub_video>'
    dub_path = dub_raw
    source_meta: dict[str, Any] = {}
    if not dub_raw:
        require(False, 'rocm_dub_source',
                '无损配音模式必须上传待配音原视频（--dub，本地 MP4/MOV，H.264 或 HEVC）。')
        dub_path = '<dub_video>'
    elif source_placeholder:
        if not preview:
            require(False, 'rocm_dub_source',
                    '无损配音模式必须上传待配音原视频（--dub，本地 MP4/MOV，H.264 或 HEVC）。')
    else:
        src = Path(dub_raw)
        require(src.is_file(), 'rocm_dub_source', f'找不到待配音源视频：{dub_raw}')
        if src.is_file():
            require(src.suffix.lower() in _ROCM_DUB_SOURCE_EXTS, 'rocm_dub_source_format',
                    '无损配音源视频仅支持本地 MP4/MOV 容器（.mp4/.mov/.m4v，H.264 或 HEVC 视频流）。')
            if src.suffix.lower() in _ROCM_DUB_SOURCE_EXTS:
                probed = app_attr('probe_media_file', _probe_media_file)(src)
                if not probed.get('probed'):
                    require(False, 'rocm_dub_source_format',
                            '无法读取待配音源视频信息，请确认文件是有效的本地 MP4/MOV（H.264/HEVC）且 ffprobe 可用。')
                else:
                    source_meta = probed

    audio_mode = (getattr(req, 'audio_mode', '') or 'generate').strip().lower() or 'generate'
    require(audio_mode == 'generate', 'rocm_dub_audio',
            '无损配音会生成新的 32kHz 双声道音轨，--audio 仅支持 generate，不能与静音 (none)、保留原声 (forced)、自动 (auto) 或外挂音轨同时使用。')

    unsupported: list[str] = []
    if submode not in ('', 'standard', 'dub'):
        unsupported.append(f'子模式 {submode}')
    if ((getattr(req, 'extend_clip', '') or '').strip()
            or int(getattr(req, 'extend_frames', 0) or 0) != 0
            or getattr(req, 'extend_at', None) is not None
            or bool(getattr(req, 'extend_no_audio', False))
            or bool(getattr(req, 'extend_soft', False))):
        unsupported.append('视频续写 (--extend)')
    if ((getattr(req, 'canvas_path', '') or '').strip()
            or (getattr(req, 'mask_path', '') or '').strip()
            or bool(getattr(req, 'mask_invert', False))
            or int(getattr(req, 'mask_grow', 0) or 0) != 0
            or int(getattr(req, 'mask_feather', 0) or 0) != 0):
        unsupported.append('局部重绘 (--canvas/--mask)')
    if bool(getattr(req, 'facefix', False)):
        unsupported.append('FaceFix')
    if ((getattr(req, 'ref_image', '') or '').strip()
            or [x for x in (getattr(req, 'ref_items', None) or []) if str(x or '').strip()]
            or (getattr(req, 'first_frame', '') or '').strip()
            or (getattr(req, 'last_frame', '') or '').strip()):
        unsupported.append('参考图或首尾帧 (--ref/--first-frame/--last-frame)')
    if getattr(req, 'shots', None):
        unsupported.append('故事板 (--shots)')
    if getattr(req, 'refmods', None):
        unsupported.append('RefMod')
    if (getattr(req, 'controlnet', 'off') or 'off').strip().lower() not in ('', 'off', 'none') \
            or (getattr(req, 'control_media', '') or '').strip():
        unsupported.append('ControlNet')
    if getattr(req, 'dials', None):
        unsupported.append('Dial')
    if (getattr(req, 'upscaler', 'off') or 'off').strip().lower() not in ('', 'off', 'none'):
        unsupported.append('像素超分 (--upscaler)')
    if (getattr(req, 'latent_upscaler', 'off') or 'off').strip().lower() not in ('', 'off', 'none'):
        unsupported.append('潜空间二采 (--latent-upscaler)')
    if (getattr(req, 'color_match', 'off') or 'off').strip().lower() not in ('', 'off', 'none'):
        unsupported.append('全图调色')
    if (getattr(req, 'lora', 'auto') or 'auto').strip().lower() not in ('', 'auto', 'none'):
        unsupported.append('LoRA (--lora 仅支持 none)')
    if (getattr(req, 'lora2', '') or '').strip().lower() not in ('', 'none') or getattr(req, 'extra_loras', None):
        unsupported.append('附加 LoRA')
    if (getattr(req, 'lora_mode', 'auto') or 'auto').strip().lower() not in ('', 'auto', 'none'):
        unsupported.append('LoRA 注入模式')
    if (getattr(req, 'dwd_adapter', '') or '').strip().lower() not in ('', 'none'):
        unsupported.append('DWD 适配器')
    if (getattr(req, 'guidance', '') or '').strip() or (getattr(req, 'slg', '') or '').strip():
        unsupported.append('Guidance/SLG')
    if (getattr(req, 'ref_cache', 'off') or 'off').strip().lower() not in ('', 'off') \
            or (getattr(req, 'ref_vlm_drop', 'auto') or 'auto').strip().lower() not in ('', 'auto', 'off') \
            or (getattr(req, 'ref_tokens', 'full') or 'full').strip().lower() not in ('', 'full'):
        unsupported.append('参考 Token 缓存/裁剪')
    require(not unsupported, 'rocm_dub_unsupported',
            '无损配音仅复用原视频画面并生成新音轨，请关闭：' + '、'.join(unsupported) + '。')
    require(not (getattr(req, 'extra_args', '') or '').strip(), 'rocm_dub_extra_args',
            'ROCm 无损配音请使用受支持的表单参数，不支持附加 CLI 参数。')

    preset = (getattr(req, 'rocm_video_preset', '') or '').strip().lower()
    require(preset in ('', 'default', 'none', 'off'), 'rocm_dub_preset',
            '无损配音不支持视频推理路线预设（--video-preset 仅接受默认值）。')
    require(not bool(getattr(req, 'rocm_lightx_sol', False))
            and not bool(getattr(req, 'rocm_vae_ck', False))
            and not bool(getattr(req, 'rocm_lora_wmma', False)), 'rocm_dub_preset',
            '无损配音不支持 LightX2V SOL、WMMA 或 CK INT8 快速解码开关。')

    cache = (getattr(req, 'step_cache', 'off') or 'off').strip().lower()
    require(cache in ('', 'off') and getattr(req, 'step_cache_thresh', None) is None
            and getattr(req, 'step_cache_alpha', None) is None, 'rocm_dub_step_cache',
            '无损配音要求关闭步间缓存（--step-cache off），不支持 TeaCache/Taylor 或阈值/系数。')
    require(not (getattr(req, 'knots', '') or '').strip(), 'rocm_dub_knots',
            '无损配音使用 Euler 时间表，不支持自定义 Sigmas（--knots）。')
    sampler_raw = (getattr(req, 'sampler', 'auto') or 'auto').strip().lower()
    require(sampler_raw in ('', 'auto', 'euler'), 'rocm_dub_sampler',
            '无损配音仅支持 Euler 采样（--sampler euler），不支持 LCM 或其他采样器。')
    spark_mode = (getattr(req, 'spark_mode', 'auto') or 'auto').strip().lower()
    require(spark_mode in ('', 'auto', 'off')
            and getattr(req, 'spark_tau', None) is None
            and getattr(req, 'spark_warmup', None) is None
            and getattr(req, 'spark_min_rows', None) is None, 'rocm_dub_spark',
            '无损配音不支持 Spark 稀疏注意力及 Spark 参数。')
    window_mode = (getattr(req, 'window_mode', 'auto') or 'auto').strip().lower()
    require(window_mode in ('', 'auto', 'off'), 'rocm_dub_window',
            '无损配音不支持自定义长视频分窗（--window-frames/--window-overlap）。')
    crf_val = getattr(req, 'crf', 16)
    try:
        crf_ok = int(crf_val if crf_val is not None else 16) == 16
    except (TypeError, ValueError):
        crf_ok = False
    require(crf_ok and (getattr(req, 'pix_fmt', 'yuv420p') or 'yuv420p') == 'yuv420p', 'rocm_dub_format',
            '无损配音直接复制原视频码流（-c:v copy），不支持修改 CRF 或色彩格式。')
    quant_ok = ((getattr(req, 'dit_quant', 'auto') or 'auto').strip().lower() in ('', 'auto', 'w4a8', 'int4')
                and (getattr(req, 'vae_dec_quant', 'auto') or 'auto').strip().lower() in ('', 'auto', 'int8')
                and (getattr(req, 'vae_enc_quant', 'auto') or 'auto').strip().lower() in ('', 'auto')
                and (getattr(req, 'cuda_graph', 'auto') or 'auto').strip().lower() in ('', 'auto', 'off')
                and _normalize_text_quant((cfg.get('text_quant') if isinstance(cfg, dict) else '') or 'auto') in ('auto', 'int8'))
    require(quant_ok, 'rocm_dub_format',
            '无损配音请使用分组 INT4 视频底座、INT8 文本塔与 INT8 视频 VAE，并保持默认精度选项。')

    prompt_text = (getattr(req, 'prompt', '') or '').strip()
    require(bool(prompt_text), 'rocm_dub_prompt',
            '请输入无损配音提示词（描述画面与声音，1–512 tokens，不能为空）。')

    try:
        cfg_val = float(req.cfg if getattr(req, 'cfg', None) is not None else 1.0)
    except (TypeError, ValueError):
        cfg_val = float('nan')
    cfg_valid = math.isfinite(cfg_val) and cfg_val >= 1.0
    require(cfg_valid, 'rocm_dub_cfg', '无损配音 CFG 须为不小于 1 的有限数值。')
    neg_text = (getattr(req, 'prompt_neg', '') or '').strip()
    neg_arg = (negative or '').strip()
    neg_cli = neg_arg or ('@negative.txt' if neg_text else '')
    has_neg = bool(neg_cli)
    if cfg_valid:
        require((cfg_val > 1.0) == has_neg, 'rocm_dub_cfg',
                '无损配音 CFG 大于 1 时必须填写负向提示词；CFG 为 1 时不能填写负向提示词。')

    try:
        raw_steps = int(getattr(req, 'steps', 0) or 0)
    except (TypeError, ValueError):
        raw_steps = -1
    require(0 <= raw_steps <= 1000, 'rocm_dub_steps', '无损配音步数须为 1–1000，或留空使用默认 25 步。')
    steps = raw_steps or 25
    shift_raw = (getattr(req, 'shift', '') or '').strip()
    if not shift_raw:
        shift = '6/3'
        shift_ok = True
    else:
        try:
            sv, sa = map(float, shift_raw.split('/'))
            shift_ok = math.isfinite(sv) and math.isfinite(sa) and sv > 0 and sa > 0
        except (TypeError, ValueError):
            shift_ok = False
        shift = shift_raw
    require(shift_ok, 'rocm_dub_shift', '无损配音偏移须为两项正数，例如 6/3。')
    try:
        seed_val = int(req.seed if getattr(req, 'seed', None) is not None else -1)
    except (TypeError, ValueError):
        seed_val = -2
    require(seed_val >= -1, 'rocm_dub_seed', '无损配音随机种子须为 -1（随机）或非负整数。')

    attention = (getattr(req, 'attn_quant', 'auto') or 'auto').strip().lower() or 'auto'
    advertised = caps.get('video_attention')
    allowed_attention = [v for v in (advertised if isinstance(advertised, list) else ['bf16'])
                         if v in _ROCM_DUB_ALLOWED_ATTENTION]
    require(attention == 'auto' or attention in allowed_attention, 'rocm_dub_attention',
            f'当前引擎不支持所选的配音注意力模式 {attention}；可用：{", ".join(allowed_attention) or "自动"}。')

    explicit_size = ''
    size_raw = (getattr(req, 'size', '') or '').strip()
    if (getattr(req, 'aspect', '') or '').strip().lower() == 'custom' and size_raw:
        m = re.fullmatch(r'\s*(\d{2,5})\s*[xX×*]\s*(\d{2,5})\s*', size_raw)
        if m:
            sw, sh = int(m.group(1)), int(m.group(2))
            if 64 <= sw <= 4096 and 64 <= sh <= 4096 and sw % 32 == 0 and sh % 32 == 0:
                explicit_size = f'{sw}x{sh}'
        require(bool(explicit_size), 'rocm_dub_size',
                '无损配音条件网格须为 64–4096 且为 32 的倍数（例如 1280x704）；--size 仅改变条件网格，不改变原视频输出分辨率。')

    out_raw = (output or '').strip()
    out_p = Path(out_raw) if out_raw else None
    require(bool(out_raw) and out_p.suffix.lower() == '.mp4', 'rocm_dub_output',
            '无损配音输出必须是不存在的 .mp4 文件路径（-o NEW.mp4）。')
    if out_raw and out_p.suffix.lower() == '.mp4' and not preview:
        require(not out_p.exists(), 'rocm_dub_output',
                f'无损配音输出路径已存在（-o 必须是不存在的新文件）：{out_raw}')
        require(out_p.parent.is_dir(), 'rocm_dub_output',
                f'无损配音输出目录不存在：{out_p.parent}')

    models_dir = str((cfg or {}).get('models_dir') or '').strip() if isinstance(cfg, dict) else ''
    require(bool(models_dir), 'rocm_dub_models_dir', '请先配置模型目录（--models DIR）。')
    extra_roots = app_attr("_fallback_model_roots", _fallback_model_roots)(cfg or {}, doc)
    scan = app_attr("scan_models_directory", _scan_models_directory)(
        Path(models_dir) if models_dir else None, gpu_cc=0,
        extra_roots=extra_roots, tela_version=str(doc.get('tela_version') or ''))

    def spec(item: dict[str, Any], fallback: str = 'auto') -> str:
        return str(item.get('abs_path') or item.get('matched_file') or item.get('filename') or fallback)

    requested_ckpt = (getattr(req, 'checkpoint', 'auto') or 'auto').strip()
    din = {}
    if requested_ckpt.lower() not in ('', 'auto'):
        req_norm = requested_ckpt.replace('\\', '/').lower()
        req_base = Path(requested_ckpt.replace('\\', '/')).name.lower()
        if req_base.startswith('viggle-remake-'):
            require(False, 'rocm_dub_checkpoint',
                    f'无损配音拒绝 Viggle Remake 专用模型 {requested_ckpt}，请选择 FL2VA 或 Ref2VA 分组 INT4 视频底座。')
        else:
            for d in scan.get('available_dit') or []:
                if not isinstance(d, dict):
                    continue
                fn = str(d.get('filename') or '').replace('\\', '/').lower()
                ap = str(d.get('abs_path') or '').replace('\\', '/').lower()
                if req_norm in (fn, ap) or req_base == Path(fn).name:
                    din = d
                    break
            if din and (din.get('role') not in ('fl2va', 'ref2va') or din.get('precision') != 'int4'
                        or not din.get('rocm_video_int4') or din.get('compatible') is False):
                require(False, 'rocm_dub_checkpoint',
                        f'指定模型 {requested_ckpt} 不是可用的 FL2VA / Ref2VA 分组 INT4 视频底座。')
                din = {}
            require(bool(din), 'rocm_dub_checkpoint',
                    f'找不到无损配音所需的分组 INT4 视频底座 {requested_ckpt}（FL2VA 或 Ref2VA）。')
    else:
        dits = _rocm_video_dits(scan)
        din = dits[0] if dits else {}
        require(bool(din), 'rocm_dub_checkpoint',
                '无损配音需要已安装的 FL2VA 或 Ref2VA 分组 INT4 视频底座（minimax-h3-fl2va-int4.safetensors / minimax-h3-ref2va-int4.safetensors）。')

    tes = [t for t in (scan.get('available_text_encoders') or []) if isinstance(t, dict) and t.get('precision') == 'int8']
    official_te = next((t for t in tes
                        if Path(str(t.get('filename') or '').replace('\\', '/')).name.lower() == _ROCM_DUB_TEXT_ENCODER.lower()), None)
    requested_te = (getattr(req, 'text_encoder', '') or '').strip()
    te_record: dict[str, Any] = {}
    if requested_te.lower() in ('', 'auto'):
        te_record = official_te or (tes[0] if tes else {})
    else:
        req_norm = requested_te.replace('\\', '/').lower()
        req_base = Path(requested_te.replace('\\', '/')).name.lower()
        exact = [t for t in (scan.get('available_text_encoders') or []) if isinstance(t, dict)
                 and (str(t.get('filename') or '').replace('\\', '/').lower() == req_norm
                      or str(t.get('abs_path') or '').replace('\\', '/').lower() == req_norm
                      or Path(str(t.get('filename') or '').replace('\\', '/')).name.lower() == req_base)]
        te_record = next((t for t in exact if t.get('precision') == 'int8'), {})
        require(bool(te_record), 'rocm_dub_text',
                f'无损配音文本编码器 {requested_te} 不是可用的 Qwen3-VL INT8 ConvRot（precision=int8）。')
    require(bool(te_record), 'rocm_dub_text',
            f'无损配音需要已安装的 Qwen3-VL INT8 ConvRot 文本编码器（{_ROCM_DUB_TEXT_ENCODER}）。')

    vae_entry, vae_spec = _rocm_swap_catalog_spec(scan, 'video_vae_int8')
    require(bool(vae_entry.get('installed')), 'rocm_dub_video_vae',
            '无损配音需要 INT8 ConvRot 视频 VAE（video_vae_int8）。')
    audio_entry, audio_vae_spec = _rocm_swap_catalog_spec(scan, 'audio_vae_fp32')
    require(bool(audio_entry.get('installed')), 'rocm_dub_audio_vae',
            '无损配音需要 FP32 音频 VAE（audio_vae_fp32）以生成新音轨。')

    tokenizer = _resolve_rocm_tokenizer(models_dir, scan, extra_roots)
    require(bool(tokenizer), 'rocm_dub_tokenizer',
            '无损配音需要 Qwen2.5 tokenizer 目录（需含 vocab.json 与 merges.txt，可放在 models/text_encoders/qwen25_tokenizer 或设置 TELA_TOKENIZER）。')

    ffmpeg = app_attr("find_tool", _find_tool)('ffmpeg')
    ffprobe = app_attr("find_tool", _find_tool)('ffprobe')
    require(bool(ffmpeg), 'rocm_dub_ffmpeg', '无损配音需要安装包含 libx264 与 AAC 的 FFmpeg。')
    require(bool(ffprobe), 'rocm_dub_ffprobe', '无损配音需要 ffprobe 读取源视频并核对无损封装。')

    prompt_cli = (prompt or '').strip() or '@prompt.txt'
    neg_cli_emit = neg_cli if (cfg_valid and cfg_val > 1.0 and has_neg) else ''
    ckpt_spec = spec(din, 'minimax-h3-fl2va-int4.safetensors')
    te_spec = spec(te_record, _ROCM_DUB_TEXT_ENCODER)

    cmd: list[str] = [str(_tela_exe()), 'render', *app_attr("_device_cli_flags", _device_cli_flags)(doc, cfg or {})]
    cmd += [
        '--models', models_dir,
        '--checkpoint', ckpt_spec,
        '--text-encoder', te_spec,
        '--video-vae', vae_spec,
        '--audio-vae', audio_vae_spec,
        '--tokenizer', tokenizer or '<tokenizer>',
        '--prompt', prompt_cli,
    ]
    if explicit_size:
        cmd += ['--size', explicit_size]
    cmd += [
        '--audio', 'generate',
        '--steps', str(steps),
        '--sampler', 'euler',
        '--shift', shift,
        '--cfg', f'{cfg_val:g}' if cfg_valid else '1',
        '--seed', str(seed_val if seed_val >= -1 else -1),
    ]
    if neg_cli_emit:
        cmd += ['--prompt-neg', neg_cli_emit]
    if attention != 'auto' and attention in allowed_attention:
        cmd += ['--quant', f'attn={attention}']
    budget = ''
    policy = (cfg or {}).get('vram_policy', 'auto') if isinstance(cfg, dict) else 'auto'
    mode = (cfg or {}).get('vram_budget_mode', 'recommended') if isinstance(cfg, dict) else 'recommended'
    if mode == 'custom' and isinstance(cfg, dict) and cfg.get('vram_budget_custom_gb'):
        budget = _format_vram_budget_gb(float(cfg['vram_budget_custom_gb']))
    elif mode == 'low' or policy == 'low_vram':
        budget = compute_vram_budget_presets(float(doc.get('vram_total_gb') or 0))['low_flag']
    if budget:
        cmd += ['--vram-budget', budget]
    cmd += compute_ram_budget_flags(cfg if isinstance(cfg, dict) else {}, spill_dir_supported=False)
    cmd += [
        '--ffmpeg', str(ffmpeg or 'ffmpeg'),
        '--ffprobe', str(ffprobe or 'ffprobe'),
        '--dub', str(dub_path),
        '-o', out_raw,
    ]

    src_w, src_h = int(source_meta.get('width') or 0), int(source_meta.get('height') or 0)
    src_frames = int(source_meta.get('nb_frames') or 0)
    if src_frames <= 0 and float(source_meta.get('duration') or 0.0) > 0:
        src_frames = int(round(float(source_meta['duration']) * 24.0))
    padded = _calc_h3_tail_pad_frames(src_frames)[0] if src_frames > 0 else 0
    if src_w > 0 and src_h > 0:
        eff_size = f'{src_w}x{src_h}'
    else:
        try:
            eff_size = _rocm_output_size(req)
        except Exception:
            eff_size = '256x256'
    status_label = '设备已验证' if validated else '设备尚未实机验证'
    cfg_text = f'{cfg_val:g}' if cfg_valid else '1'
    summary = (f'ROCm · {_ROCM_DUB_WORKFLOW} · {eff_size} · 24 fps · Euler {steps} 步 · CFG {cfg_text} · '
               f'-c:v copy · {status_label}')
    eff = {
        'checkpoint': str((din or {}).get('filename') or ckpt_spec),
        'ckpt_role': str((din or {}).get('role') or ''),
        'ckpt_precision': 'int4',
        'text_encoder': str((te_record or {}).get('filename') or te_spec),
        'video_vae': vae_spec,
        'audio_vae': audio_vae_spec,
        'tokenizer': tokenizer,
        'ffmpeg': str(ffmpeg or 'ffmpeg'),
        'ffprobe': str(ffprobe or 'ffprobe'),
        'lora': 'none',
        'lora_strength': None,
        'lora_mode': 'none',
        'extra_loras': [],
        'step_cache': 'off',
        'step_cache_thresh': None,
        'step_cache_alpha': None,
        'attn_quant': attention,
        'rocm_video_preset': '',
        'rocm_lightx_sol': False,
        'rocm_vae_ck': False,
        'rocm_lora_wmma': False,
        'video_submode': 'dub',
        'rocm_workflow': _ROCM_DUB_WORKFLOW,
        'visual_inputs': 0,
        'reference_videos': 0,
        'size': eff_size,
        'stage2_size': eff_size,
        'final_size': eff_size,
        'frames': src_frames,
        'padded_frames': padded,
        'steps': steps,
        'step_desc': f'Euler {steps} 步',
        'sampler': 'euler',
        'knots': '',
        'shift': shift,
        'cfg': cfg_val if cfg_valid else 1.0,
        'audio_mode': 'generate',
        'audio_arg': 'generate',
        'dub_video': str(dub_path),
        'dub_source': str(dub_path),
        'video_copy': 'copy',
        'video_dub': True,
        'video_dub_device_validated': validated,
        'use_window': False,
        'window_frames': 0,
        'window_overlap': 0,
        'window_blend': 'auto',
        'window_rope': 'local',
        'vram_budget': budget,
        'upscaler': '',
        'upscaler_family': '',
        'latent_upscaler': '',
        'latent_upscaler_scale': 1.0,
        'controlnet': '',
        'control': '',
        'dials': [],
        'gpu_limit': 0,
        'gpu_device': int(doc.get('gpu_device') or 0),
        'gpu_count': int(doc.get('gpu_count') or 1),
    }
    return {
        'ok': not conflicts,
        'cmd': cmd,
        'cmd_display': _format_cmd_display(cmd),
        'effective': eff,
        'vram_plan': {
            'level': 'err' if conflicts else 'ok',
            'summary': summary,
            'vram_total_gb': float(doc.get('vram_total_gb') or 0.0),
            'vram_free_gb': float(doc.get('vram_free_gb') or 0.0),
            'vram_budget': budget,
            'commit_tight': False,
            'use_window': False,
        },
        'conflicts': conflicts,
        'model_conflicts': [],
        'has_errors': bool(conflicts),
        'has_hard_errors': bool(conflicts),
        'has_warnings': False,
    }


def _rocm_apply_cross_route_conflicts(plan: dict[str, Any], *, route: str,
                                      extend_requested: bool = False,
                                      dub_requested: bool = False) -> dict[str, Any]:
    """Keep combined-tree mutual-exclusion codes readable for every route selector."""
    conflicts = plan.setdefault('conflicts', [])
    cross = False
    if route == 'inpaint' and extend_requested:
        _add_conflict(conflicts, cid='rocm_video_extend_inpaint_mutex', layer='L0',
                      severity='error', hard=True,
                      message='`--extend` 视频续写与局部重绘（--canvas/--mask）互斥，请关闭局部重绘。')
        cross = True
    elif route == 'extend' and dub_requested:
        _add_conflict(conflicts, cid='rocm_dub_unsupported', layer='L0',
                      severity='error', hard=True,
                      message='无损配音仅复用原视频画面并生成新音轨，请关闭：视频续写 (--extend)。')
        cross = True
    if cross:
        plan['ok'] = False
        plan['cmd'] = []
        plan['cmd_display'] = ''
        plan['has_errors'] = True
        plan['has_hard_errors'] = True
    return plan


def _compile_rocm_video(req: 'VideoGenReq', cfg: dict[str, Any], doc: dict[str, Any],
                        output: str, prompt: str, negative: str, preview: bool) -> dict[str, Any]:
    """Only emit flags implemented by the installed native H3 video engine."""
    submode = (getattr(req, 'video_submode', 'standard') or 'standard').strip().lower()
    canvas_p = (getattr(req, 'canvas_path', '') or '').strip()
    dub_requested = bool((getattr(req, 'dub_video', '') or '').strip()) or submode == 'dub'
    extend_requested = bool((getattr(req, 'extend_clip', '') or '').strip()) or submode == 'extend'
    if submode == 'inpaint' or (canvas_p and submode not in ('extend', 'dub')):
        plan = _compile_rocm_video_inpaint(req, cfg, doc, output, prompt, negative, preview)
        return _rocm_apply_cross_route_conflicts(plan, route='inpaint', extend_requested=extend_requested)
    if submode == 'extend' or extend_requested:
        plan = _compile_rocm_video_extend(req, cfg, doc, output, prompt, negative, preview)
        return _rocm_apply_cross_route_conflicts(plan, route='extend', dub_requested=dub_requested)
    conflicts = []
    def require(ok, cid, detail):
        if not ok:
            _add_conflict(conflicts, cid=cid, layer='L0', severity='error', hard=True, message=detail)

    if ((getattr(req, 'video_submode', '') or '').strip().lower() == 'dub'
            or dub_requested):
        return _compile_rocm_dub(req, cfg, doc, output, prompt, negative, preview)

    caps = doc.get('capabilities') or {}
    require(caps.get('video') and caps.get('text_to_video'), 'rocm_video_missing', '请更新支持文生视频的 ROCm 引擎。')
    require(doc.get('hip_device_ok') is not False, 'rocm_device_missing', '未找到所选 HIP 设备。')
    models = cfg.get('models_dir', '')
    extra_roots = app_attr("_fallback_model_roots", _fallback_model_roots)(cfg, doc)
    scan = app_attr("scan_models_directory", _scan_models_directory)(Path(models) if models else None, gpu_cc=0,
            extra_roots=extra_roots, tela_version=doc.get('tela_version', ''))
    refmod_errors: list[str] = []
    refmod_entries = _parse_refmod_entries(
        list(getattr(req, 'refmods', None) or []),
        scan_refmods=scan.get('available_refmods'),
        strict=True,
        errors=refmod_errors,
    )
    refmod_failed = False
    if refmod_errors:
        require(False, 'rocm_refmod_invalid', 'RefMod 参数无效：' + '；'.join(refmod_errors[:3]))
        refmod_failed = True
    if refmod_entries:
        rm_cap = _rocm_refmod_contract(doc)
        if not rm_cap['render']:
            require(False, 'rocm_refmod_capability', _rocm_refmod_reason(doc))
            refmod_failed = True
        audio_bad = [rm['name'] for rm in refmod_entries if not rm.get('has_visual', True)]
        if audio_bad:
            require(False, 'rocm_refmod_audio',
                    'RefMod 仅支持视觉参考模块，不能使用纯音频 RefMod：' + '、'.join(audio_bad) + '。')
            refmod_failed = True
        missing_refs: list[str] = []
        for rm in refmod_entries:
            explicit = bool(rm.get('explicit_path'))
            abs_path = str(rm.get('abs_path') or '').strip()
            if explicit:
                candidate = Path(abs_path) if abs_path else Path(str(rm.get('name') or ''))
                if not candidate.is_file():
                    missing_refs.append(str(rm.get('name') or ''))
            else:
                if not rm.get('scan_found'):
                    missing_refs.append(str(rm.get('name') or ''))
                elif abs_path and not Path(abs_path).is_file():
                    missing_refs.append(str(rm.get('name') or ''))
        if missing_refs:
            require(False, 'rocm_refmod_missing',
                    '找不到 RefMod 权重或文件不存在：' + '、'.join(missing_refs)
                    + '。请选择模型管家中的可用模块或重新编译 RefMod。')
            refmod_failed = True
    if refmod_entries and (submode not in ('standard', 'fl2va', 'multiref') or getattr(req, 'shots', None)):
        require(False, 'rocm_refmod_route',
                '视觉 RefMod 仅支持标准 FL2VA/Ref2VA 视频生成，不支持故事板（--shots）或其他视频子模式。')
        refmod_failed = True
    role, visual_flags, workflow = _rocm_video_inputs(req, caps, preview, require, refmods=refmod_entries)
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
    lu_raw = str(getattr(req, 'latent_upscaler', 'off') or 'off').strip()
    lu_requested = lu_raw.lower() not in ('', 'off', 'none')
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
    up_raw = str(getattr(req, 'upscaler', 'off') or 'off').strip()
    up_requested = up_raw.lower() not in ('', 'off', 'none')
    if refmod_entries and up_requested:
        require(False, 'rocm_video_chained_refmod_mutex',
                'RefMod 不能与串联像素超分（--upscaler）同时使用，请关闭其中一个。')
        refmod_failed = True
    color_on = str(getattr(req, 'color_match', 'off') or 'off').strip().lower() not in ('', 'off', 'none')
    if color_on:
        require(False, 'rocm_video_post', 'ROCm 视频暂不支持全图调色，请关闭。')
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
    sv, sa = 6.0, 3.0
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
    for rm in refmod_entries:
        rows += int(rm.get('tokens') or 0) * int(rm.get('copies') or 1)
    require(rows <= 65023, 'rocm_video_rows', '视频序列超过当前引擎容量，请降低尺寸或时长。')
    up_spec = ""
    up_meta: dict[str, Any] = {}
    up_failed = False
    up_contract = _rocm_video_chained_contract(caps.get('video_upscale')) if up_requested else None
    if up_requested:
        if up_contract is None:
            require(False, 'rocm_video_post', _rocm_video_chained_reason(doc))
            up_failed = True
        else:
            up_spec, up_meta, up_conflicts = _rocm_compile_video_chained_upscaler(
                req, caps.get('video_upscale') or {}, up_contract, scan, workflow, size=size,
            )
            if up_conflicts:
                conflicts.extend(up_conflicts)
                up_spec = ""
                up_failed = True
            if lu_requested:
                require(False, 'rocm_video_chained_latent_mutex',
                        '像素超分（--upscaler）与潜空间二采（--latent-upscaler）互斥，请关闭其中一个。')
                up_spec = ""
                up_failed = True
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
    lu_spec, lu_meta = "", {"scale": 1.0, "size": "", "mode": "split", "s1": 0, "s2": 0,
                            "refine_base_steps": 0, "refine_stage2_steps": 0}
    lu_conflicts: list[dict[str, Any]] = []
    lu_contract = _rocm_video_latent_upscaler_capability(doc) if lu_requested else None
    lu_mode = "split"
    if lu_requested:
        if lu_contract is None:
            _add_conflict(lu_conflicts, cid="rocm_video_latent_upscaler_capability", layer="L0",
                          severity="error", hard=True, message=_rocm_video_latent_upscaler_reason(doc),
                          fix_label="关闭潜空间二采", fix_patch={"latent_upscaler": "off"})
        else:
            raw_mode = str(getattr(req, 'latent_upscaler_mode', 'split') or 'split').strip().lower() or "split"
            if raw_mode == "denoise":
                raw_mode = "refine"
            allowed_modes = list(lu_contract.get("modes") or [])
            if raw_mode in _ROCM_LATENT_UPSCALER_MODES and raw_mode in allowed_modes:
                lu_mode = raw_mode
            else:
                _add_conflict(lu_conflicts, cid="rocm_video_latent_upscaler_mode", layer="L1",
                              severity="error", hard=True,
                              message=f"当前 ROCm 引擎不支持潜空间二采模式 {raw_mode}；可用：{', '.join(allowed_modes) or '无'}。",
                              fix_label="关闭潜空间二采", fix_patch={"latent_upscaler": "off"})
            if pika:
                _add_conflict(lu_conflicts, cid="rocm_video_latent_upscaler_lcm", layer="L3",
                              severity="error", hard=True,
                              message="潜空间二采不支持 Pika Flex 的 LCM 采样路线，请切换到 Euler 采样或关闭潜空间二采。",
                              fix_label="关闭潜空间二采", fix_patch={"latent_upscaler": "off"})
            if caching:
                _add_conflict(lu_conflicts, cid="rocm_video_latent_upscaler_step_cache", layer="L3",
                              severity="error", hard=True,
                              message="潜空间二采要求步间缓存关闭（--step-cache off），请关闭 TeaCache/Taylor 或关闭潜空间二采。",
                              fix_label="关闭潜空间二采", fix_patch={"latent_upscaler": "off"})
            post_pixel = str(getattr(req, 'upscaler', 'off') or 'off').strip().lower() not in ('', 'off', 'none')
            post_color = str(getattr(req, 'color_match', 'off') or 'off').strip().lower() not in ('', 'off', 'none')
            if post_pixel or post_color:
                _add_conflict(lu_conflicts, cid="rocm_video_latent_upscaler_post_mutex", layer="L3",
                              severity="error", hard=True,
                              message="潜空间二采不能与像素超分（--upscaler）或全图调色同时使用；请关闭 --upscaler/全图调色或关闭潜空间二采。",
                              fix_label="关闭潜空间二采", fix_patch={"latent_upscaler": "off"})
            if not lu_conflicts:
                lu_spec, lu_meta = app_attr("_build_latent_upscaler_cli_spec", _build_latent_upscaler_cli_spec)(
                    latent_upscaler=lu_raw,
                    mode=lu_mode,
                    s1=int(getattr(req, 'latent_upscaler_s1', 0) or 0),
                    s2=int(getattr(req, 'latent_upscaler_s2', 0) or 0),
                    split_sigma=getattr(req, 'latent_upscaler_split_sigma', None),
                    denoise=float(getattr(req, 'latent_upscaler_denoise', 0.45)
                                  if getattr(req, 'latent_upscaler_denoise', None) is not None else 0.45),
                    scale=float(getattr(req, 'latent_upscaler_scale', 2.0) or 2.0),
                    size=str(getattr(req, 'latent_upscaler_size', '') or ''),
                    scan=scan,
                    doc=doc,
                    conflicts=lu_conflicts,
                    submode=submode or 'standard',
                    eff_steps=steps,
                    valid_knots=CZX_15STEP_KNOTS if czx else '',
                    default_total_steps=steps,
                    has_dwd=bool(str(getattr(req, 'dwd_adapter', '') or '').strip().lower() not in ('', 'none')),
                    has_pixel_upscaler=post_pixel,
                    is_remake=False,
                    denoise_val=float(getattr(req, 'denoise', 1.0) if getattr(req, 'denoise', None) is not None else 1.0),
                    audio_arg=audio,
                    use_window=False,
                    tela_caps={"latent_upscaler": True, "shots_upscaler_fixed": True},
                )
                if lu_spec and not any(c.get("severity") == "error" for c in lu_conflicts):
                    lu_s1 = int(lu_meta.get("s1") or 0)
                    lu_s2 = int(lu_meta.get("s2") or 0)
                    lu_total = lu_s1 + lu_s2
                    if lu_mode == "split":
                        if czx:
                            czx_steps = len([p for p in CZX_15STEP_KNOTS.split(',') if p.strip()]) - 1
                            if lu_total != czx_steps:
                                _add_conflict(lu_conflicts, cid="latent_upscaler_split_steps_mismatch", layer="L3",
                                              severity="error", hard=True,
                                              message=f"潜空间 Split 步数 S1+S2 ({lu_s1}+{lu_s2}={lu_total}) 与 CZX 曲线步数 ({czx_steps}) 不一致。",
                                              fix_label="清空 Sigmas 自动调度", fix_patch={"knots": "", "steps": 0})
                        elif steps and lu_total != int(steps):
                            _add_conflict(lu_conflicts, cid="latent_upscaler_split_steps_mismatch", layer="L3",
                                          severity="error", hard=True,
                                          message=f"潜空间 Split 步数 S1+S2 ({lu_s1}+{lu_s2}={lu_total}) 与采样步数 (`--steps {int(steps)}`) 不一致。",
                                          fix_label=f"步数设为 {lu_total}", fix_patch={"steps": lu_total})
                        raw_sigma = getattr(req, 'latent_upscaler_split_sigma', None)
                        if raw_sigma is not None and not any(c.get("id") == "latent_upscaler_invalid_split_sigma" for c in lu_conflicts):
                            try:
                                sigma_val = float(raw_sigma)
                            except (TypeError, ValueError):
                                sigma_val = float("nan")
                            if math.isfinite(sigma_val) and 0.0 < sigma_val < 1.0:
                                if czx:
                                    full = [float(p) for p in CZX_15STEP_KNOTS.split(',') if p.strip()]
                                else:
                                    full = _rocm_latent_shifted_sigmas(lu_total, float(sv) if valid_shift else 6.0)
                                bound = full[lu_s1 - 1] if 1 <= lu_s1 <= len(full) else 0.0
                                if not (bound > 0.0 and sigma_val < bound):
                                    _add_conflict(lu_conflicts, cid="latent_upscaler_invalid_split_sigma", layer="L3",
                                                  severity="error", hard=True,
                                                  message=f"潜空间 Split 分界噪声 split={sigma_val:g} 必须小于当前调度第 {lu_s1} 步的 sigma 上界 {bound:.4f}。",
                                                  fix_label="清空手动阈值", fix_patch={"latent_upscaler_split_sigma": None})
                    if not any(c.get("id") == "latent_upscaler_invalid_size" for c in lu_conflicts):
                        sz_meta = str(lu_meta.get("size") or "")
                        if sz_meta:
                            m_sz = re.fullmatch(r"(\d+)x(\d+)", sz_meta)
                            tw2, th2 = (int(m_sz.group(1)), int(m_sz.group(2))) if m_sz else (0, 0)
                        else:
                            sc_val = ctypes.c_float(float(lu_meta.get("scale") or 2.0)).value
                            tw2 = _rocm_round_to_32(float(w) * float(sc_val))
                            th2 = _rocm_round_to_32(float(h) * float(sc_val))
                        target_rows = (((padded - 5) // 17 * 5 + 2) * (tw2 // 32) * (th2 // 32)
                                       + 2 * ((padded * 5 + 1) // 3))
                        if (tw2 <= 0 or th2 <= 0 or min(tw2, th2) < 64 or max(tw2, th2) > 4096
                                or target_rows > 65023):
                            _add_conflict(lu_conflicts, cid="latent_upscaler_invalid_size", layer="L3",
                                          severity="error", hard=True,
                                          message=f"潜空间二采目标分辨率 {tw2}x{th2} 超出引擎范围（边长 64–4096，序列行数不超过 65023）。",
                                          fix_label="改用 2× 倍率", fix_patch={"latent_upscaler_size": ""})
        if any(c.get("severity") == "error" for c in lu_conflicts):
            lu_spec = ""
        conflicts.extend(lu_conflicts)
    lu_failed = bool(lu_requested and not lu_spec)
    video_dits = [d for d in _rocm_video_dits(scan) if not role or d['role'] == role]
    dit = select(req.checkpoint, video_dits)
    te = select(req.text_encoder, [x for x in scan.get('available_text_encoders', []) if x.get('precision') == 'int8'])
    catalog = {c['id']: c for c in scan.get('catalog', []) if c.get('installed')}
    needed = {'fl2va': 'FL2VA', 'ref2va': 'Ref2VA'}.get(role, 'FL2VA 或 Ref2VA')
    require(dit, 'rocm_video_dit', f'{workflow} 需要已安装的 {needed} 分组 INT4 视频底座，建议选择自动。')
    require(te, 'rocm_video_text', '需要已安装的 Qwen3-VL INT8 文本编码器。')
    require('video_vae_int8' in catalog, 'rocm_video_vae', '需要 INT8 ConvRot 视频 VAE。')
    require(audio == 'none' or 'audio_vae_fp32' in catalog, 'rocm_audio_vae', '有声视频需要 FP32 音频 VAE。')
    tokenizer = _resolve_rocm_tokenizer(models, scan, extra_roots)
    require(bool(tokenizer), 'rocm_video_tokenizer',
            '缺少 Qwen2.5 tokenizer 目录（需含 vocab.json 与 merges.txt，可放在 models/text_encoders/qwen25_tokenizer 或设置 TELA_TOKENIZER）。')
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
    if tokenizer:
        cmd += ['--tokenizer', tokenizer]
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
    if guide_count or up_requested:
        ffprobe = app_attr("find_tool", _find_tool)('ffprobe')
        require(ffprobe, 'rocm_video_ffprobe',
                '视频参考或串联像素超分需要 ffprobe 读取画幅、方向与输出校验。')
        cmd += ['--ffprobe', str(ffprobe or 'ffprobe')]
    cmd += visual_flags
    if refmod_entries and not refmod_failed:
        for rm in refmod_entries:
            cmd += ['--refmod', rm['spec']]
    if lu_spec and not up_requested:
        cmd += ['--latent-upscaler', lu_spec]
    if up_spec and not up_failed and not any(c.get('severity') == 'error' for c in conflicts):
        cmd += ['--upscaler', up_spec]
    preview_cli = ''
    if caps.get('video_preview') or caps.get('video_hud_v1') is True:
        preview_cli = _rocm_preview_cli_mode(cfg)
        cmd += ['--preview', preview_cli]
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
    if lu_spec and not up_requested:
        summary += f' · 潜空间二采 {lu_spec}'
        if lu_contract is not None and not lu_contract.get("device_validated"):
            summary += ' · 未实机验证'
    if up_requested and up_spec and not up_failed:
        up_label = str(up_meta.get('label') or ('SeedVR2 3B' if up_meta.get('upscaler_family') == 'seedvr2' else 'RelayVSR'))
        up_scale_i = int(round(float(up_meta.get('scale') or 2.0)))
        summary += f' · 串联超分 {up_label} ×{up_scale_i}'
        summary += ' · 已实机验证' if up_meta.get('chained_device_validated') else ' · 未实机验证'
    if refmod_entries and not refmod_failed:
        summary += f' · RefMod ×{len(refmod_entries)}'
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
               preview=preview_cli,gpu_device=doc.get('gpu_device',0),gpu_count=doc.get('gpu_count',1),
               latent_upscaler=lu_spec if not up_requested else '',
               latent_upscaler_scale=float(lu_meta.get('scale') or 2.0) if (lu_spec and not up_requested) else 1.0,
               latent_upscaler_device_validated=bool(lu_contract.get('device_validated')) if (lu_contract and lu_spec and not up_requested) else False)
    if refmod_entries:
        eff['refmods'] = [rm['spec'] for rm in refmod_entries]
    latent_meta_out = lu_meta
    if up_requested:
        up_eff = dict(up_meta)
        up_eff['upscaler'] = up_spec
        up_eff['upscaler_spec'] = up_spec
        up_eff['spec'] = up_spec
        up_eff['chained'] = True
        up_eff['base_size'] = size
        up_eff.setdefault('output_size', '')
        up_eff.setdefault('final_size', up_eff.get('output_size', ''))
        up_eff['device_validated'] = False
        up_eff['chained_device_validated'] = bool(up_meta.get('chained_device_validated'))
        for key, value in up_eff.items():
            eff[key] = value
        eff['size'] = size
        eff['output_size'] = str(up_meta.get('output_size') or '')
        eff['final_size'] = eff['output_size']
        eff['latent_upscaler'] = ''
        eff['latent_upscaler_scale'] = 1.0
        eff['latent_upscaler_device_validated'] = False
        latent_meta_out = {"scale": float(up_meta.get('scale') or 2.0), "size": eff['output_size'],
                           "mode": "chained", "s1": 0, "s2": 0,
                           "refine_base_steps": 0, "refine_stage2_steps": 0}
    if (not tokenizer or lu_failed or up_failed or refmod_failed
            or (up_requested and any(c.get('severity') == 'error' for c in conflicts))):
        cmd = []
    if up_requested and up_failed:
        eff['chained'] = True
        eff['upscaler'] = ''
        eff['upscaler_spec'] = ''
        eff['spec'] = ''
        eff['upscaler_family'] = up_meta.get('upscaler_family', '')
        eff['model'] = up_meta.get('model', '')
        eff['scale'] = up_meta.get('scale', 2.0)
        eff['upscaler_scale'] = up_meta.get('upscaler_scale', 2.0)
        eff['base_size'] = size
        eff['output_size'] = str(up_meta.get('output_size') or '')
        eff['final_size'] = eff['output_size']
        eff['device_validated'] = False
        eff['chained_device_validated'] = bool(up_meta.get('chained_device_validated'))
    return dict(ok=not conflicts, cmd=cmd,cmd_display=_format_cmd_display(cmd),effective=eff,
                latent_upscaler_meta=latent_meta_out,
                vram_plan={'summary':summary,'level':'err' if conflicts else 'ok','vram_budget':budget},
                conflicts=conflicts,model_conflicts=[],has_errors=bool(conflicts),has_hard_errors=bool(conflicts),has_warnings=False)



def _compile_rocm_video_extend(req: 'VideoGenReq', cfg: dict[str, Any], doc: dict[str, Any],
                               output: str, prompt: str, negative: str, preview: bool) -> dict[str, Any]:
    """Compile `tela render --extend <path>[:<frames>][:at=<idx>][:no-audio]` for gfx1100.

    Rejects unsupported modifiers, mutual exclusions and capability gaps with
    readable conflicts and never emits a partial command on rejection.
    """
    conflicts: list[dict[str, Any]] = []

    def require(ok: Any, cid: str, detail: str, layer: str = 'L0') -> None:
        if not ok:
            _add_conflict(conflicts, cid=cid, layer=layer, severity='error', hard=True, message=detail)

    doc = doc if isinstance(doc, dict) else {}
    caps = doc.get('capabilities') if isinstance(doc.get('capabilities'), dict) else {}
    ve = _rocm_video_extend_capability(doc)
    gate_reason = _rocm_video_extend_reason(doc)
    if ve is None:
        require(False, 'rocm_video_extend_capability', gate_reason)
    soft_allowed = _rocm_video_extend_soft_supported(ve)

    require(doc.get('hip_device_ok') is not False, 'rocm_device_missing', '未找到所选 HIP 设备。')
    require(caps.get('video') and caps.get('text_to_video'), 'rocm_video_missing',
            '请更新支持文生视频的 ROCm 引擎。')
    ffmpeg = app_attr('find_tool', _find_tool)('ffmpeg')
    ffprobe = app_attr('find_tool', _find_tool)('ffprobe')
    require(bool(ffmpeg), 'rocm_video_ffmpeg', '请安装包含 libx264 与 AAC 的 FFmpeg。')
    require(bool(ffprobe), 'rocm_video_ffprobe', '前续视频片段预检需要 ffprobe。')

    subs = (req.video_submode or 'standard').strip().lower()
    if subs not in ('', 'standard', 'extend'):
        require(False, 'rocm_video_extend_submode',
                '视频续写模式不能与其他视频子模式混用，请切换到视频续写或清除其他子模式输入。')
    if (req.dub_video or '').strip() or subs == 'dub':
        require(False, 'rocm_video_extend_dub_mutex',
                '`--extend` 视频续写与 `--dub` 无损配音互斥，不能同时使用。')
    if ((req.first_frame or '').strip() or (req.last_frame or '').strip()
            or (req.ref_image or '').strip() or any(str(x or '').strip() for x in req.ref_items)
            or bool(getattr(req, 'refmods', None))):
        require(False, 'rocm_video_extend_input_mutex',
                '`--extend` 视频续写与首尾帧（FL2VA）、参考图/视频（--ref）及 RefMod 互斥，请移除这些输入。')
    if ((req.canvas_path or '').strip() or (req.mask_path or '').strip()
            or bool(getattr(req, 'facefix', False)) or subs == 'inpaint'):
        require(False, 'rocm_video_extend_inpaint_mutex',
                '`--extend` 视频续写与局部重绘（--canvas/--mask）互斥，请关闭局部重绘。')
    if (getattr(req, 'shots', None) or []) or subs == 'shots':
        require(False, 'rocm_video_extend_shots_mutex', '`--extend` 视频续写不支持故事板连拍。')
    if ((req.lora or '').strip().lower() not in ('', 'auto', 'none')
            or bool(getattr(req, 'rocm_lightx_sol', False)) or bool(getattr(req, 'rocm_lora_wmma', False))):
        require(False, 'rocm_video_extend_lora_mutex',
                '`--extend` 视频续写不支持 --lora 加速模型或 SOL/WMMA 快档，请选择原生采样。')
    if ((getattr(req, 'lora2', '') or '').strip() not in ('', 'none')
            or bool(getattr(req, 'extra_loras', None)) or (getattr(req, 'dwd_adapter', '') or '').strip() not in ('', 'none')
            or bool(getattr(req, 'dials', None)) or (getattr(req, 'controlnet', 'off') or 'off').strip().lower() not in ('', 'off')
            or (getattr(req, 'control_media', '') or '').strip()):
        require(False, 'rocm_video_extend_adapter_mutex',
                '`--extend` 视频续写不支持额外 LoRA、DWD、ControlNet、Dial 或控制素材。')
    if (req.rocm_video_preset or '').strip():
        require(False, 'rocm_video_extend_preset_mutex',
                '`--extend` 视频续写不支持视频预设（--video-preset），请选择原生采样。')
    cache = (req.step_cache or 'off').strip().lower() or 'off'
    if cache != 'off' or req.step_cache_thresh is not None or req.step_cache_alpha is not None:
        require(False, 'rocm_video_extend_step_cache_mutex',
                '`--extend` 视频续写要求步间缓存为关闭（--step-cache off）。')
    if ((getattr(req, 'upscaler', 'off') or 'off').strip().lower() not in ('', 'off', 'none')
            or (getattr(req, 'latent_upscaler', 'off') or 'off').strip().lower() not in ('', 'off', 'none')
            or (getattr(req, 'color_match', 'off') or 'off').strip().lower() not in ('', 'off')):
        require(False, 'rocm_video_extend_post_mutex',
                '`--extend` 视频续写不支持串联超分、潜空间二采或全图调色。')
    soft_requested = bool(getattr(req, 'extend_soft', False))
    if soft_requested:
        require(False, 'rocm_video_extend_soft',
                '当前 ROCm 引擎拒绝 --extend :soft 软引导（未实现软掩码语义）；请关闭软引导。')

    audio_mode = (req.audio_mode or 'generate').strip().lower()
    if audio_mode not in ('none', 'generate', 'auto') or (getattr(req, 'audio_file', '') or '').strip():
        require(False, 'rocm_video_extend_audio',
                '视频续写音频仅支持生成（generate）或静音（none），不支持外挂音频或 forced 模式。')
    audio = 'none' if audio_mode == 'none' else 'generate'
    no_audio_flag = bool(getattr(req, 'extend_no_audio', False))
    audio_context = audio == 'generate' and not no_audio_flag
    require(audio == 'none' or caps.get('video_audio'), 'rocm_video_audio_missing', '当前引擎只支持静音视频。')

    clip_raw = (req.extend_clip or '').strip()
    placeholder = clip_raw in ('', '<extend_clip>')
    clip_path: Path | None = None
    probe_ok = False
    if not clip_raw:
        require(False, 'rocm_video_extend_clip', '视频续写模式必须上传前续视频片段（--extend）。')
    elif placeholder:
        if not preview:
            require(False, 'rocm_video_extend_clip', '视频续写模式必须上传前续视频片段（--extend）。')
    else:
        clip_path = Path(clip_raw)
        require(not clip_raw.startswith('--'), 'rocm_video_extend_clip',
                '前续视频片段路径不能以 -- 开头。')
        require(clip_path.suffix.lower() in _ROCM_VIDEO_EXTEND_EXTS, 'rocm_video_extend_clip_format',
                '前续视频片段须为本地 MP4 / MOV / MKV / WebM / AVI 视频。')
        if clip_path.suffix.lower() in _ROCM_VIDEO_EXTEND_EXTS:
            require(clip_path.is_file(), 'rocm_video_extend_clip_missing',
                    f'找不到前续视频片段：{clip_raw}')
            probe_ok = clip_path.is_file()

    prefix_frames = 0
    source_has_audio = False
    stream_info: dict[str, Any] = {}
    if probe_ok and clip_path is not None:
        meta = app_attr('probe_media_file', _probe_media_file)(clip_path)
        meta = meta if isinstance(meta, dict) else {}
        if not meta.get('probed'):
            require(False, 'rocm_video_extend_clip_probe', '无法读取前续视频片段（ffprobe 失败）。')
        else:
            prefix_frames = _rocm_extend_prefix_frames(meta)
            source_has_audio = bool(meta.get('has_audio'))
            require(prefix_frames >= _ROCM_VIDEO_EXTEND_MIN_PREFIX, 'rocm_video_extend_prefix',
                    f'前续视频片段至少需要 5 帧连续画面（当前约 {prefix_frames} 帧）。')
            stream_info = _rocm_extend_probe_streams(str(ffprobe or ''), clip_path)
            if 'has_audio' in stream_info:
                source_has_audio = bool(stream_info.get('has_audio'))

    try:
        frames = _rocm_video_extend_frames(float(req.seconds))
    except ValueError as exc:
        require(False, 'rocm_video_extend_frames', str(exc))
        frames = 0
    if frames and frames < 2:
        require(False, 'rocm_video_extend_frames', f'视频续写交付帧数至少为 2 帧（当前 {frames} 帧）。')
    grid_frames = _rocm_video_extend_grid_frames(frames) if frames > 0 else 5

    raw_k = getattr(req, 'extend_frames', 0)
    if isinstance(raw_k, bool) or not isinstance(raw_k, int):
        try:
            raw_k = int(raw_k or 0)
        except (TypeError, ValueError):
            raw_k = -1
    context_frames = 0
    if raw_k < 0:
        require(False, 'rocm_video_extend_frames', '锚定帧数不能为负数。')
    elif raw_k == 0:
        if probed_source := (probe_ok and prefix_frames > 0):
            available = min(prefix_frames, grid_frames)
            if available < _ROCM_VIDEO_EXTEND_MIN_PREFIX:
                require(False, 'rocm_video_extend_frames',
                        '前续视频片段或目标帧数不足，无法自动选择 5 帧上下文。')
            else:
                context_frames = 5 + ((available - 5) // 17) * 17
        elif frames > 0:
            context_frames = grid_frames
    elif raw_k < _ROCM_VIDEO_EXTEND_MIN_PREFIX:
        require(False, 'rocm_video_extend_frames',
                f'显式锚定帧数须为 0（自动）或至少 5 帧（当前 {raw_k} 帧）。')
        context_frames = raw_k
    else:
        context_frames = raw_k
        if probe_ok and prefix_frames > 0:
            require(raw_k <= prefix_frames, 'rocm_video_extend_frames',
                    f'锚定帧数 {raw_k} 超过前续视频片段按 24 fps 解码的前缀帧数 {prefix_frames} 帧。')

    at_val = getattr(req, 'extend_at', None)
    if at_val is not None:
        if isinstance(at_val, bool) or not isinstance(at_val, int):
            try:
                if isinstance(at_val, float) and not at_val.is_integer():
                    raise ValueError
                at_val = int(at_val)
            except (TypeError, ValueError):
                require(False, 'rocm_video_extend_at', f'接缝位置 :at 须为整数（当前 {at_val!r}）。')
                at_val = None
    if at_val is not None and frames > 0 and not (-frames <= at_val <= frames):
        require(False, 'rocm_video_extend_at', f'接缝位置 :at 须在 [-N, N] 范围内（当前 N={frames}，at={at_val}）。')

    if audio_context and probe_ok:
        require(source_has_audio, 'rocm_video_extend_audio_missing',
                '当前前续视频片段没有音轨；请勾选 :no-audio 跳过原声参考，或将音频模式设为静音（--audio none）。')
        if source_has_audio:
            require(bool(stream_info), 'rocm_video_extend_clip_probe',
                    '无法读取前续视频片段音频流信息（ffprobe 失败）。')
            v_start = stream_info.get('video_start')
            a_start = stream_info.get('audio_start')
            require(v_start is not None and a_start is not None, 'rocm_video_extend_audio_sync',
                    '前续视频片段缺少音画起始时间戳，无法校验 1 ms 同步限制；请重新封装或使用 :no-audio。')
            if v_start is not None and a_start is not None:
                delta = abs(float(v_start) - float(a_start))
                require(delta <= 0.001, 'rocm_video_extend_audio_sync',
                        f'前续视频片段音画起点相差 {delta * 1000:.2f} ms，超过 1 ms 同步限制；请对齐音轨或使用 :no-audio。')
            channels = stream_info.get('audio_channels')
            require(channels in (1, 2), 'rocm_video_extend_audio_format',
                    f'前续视频片段音频须为单声道或双声道（当前 {channels} 声道），请转码或使用 :no-audio。')
            rate = stream_info.get('audio_rate')
            require(isinstance(rate, int) and 0 < rate <= 1_000_000, 'rocm_video_extend_audio_format',
                    f'前续视频片段音频采样率无效（{rate}），请转码或使用 :no-audio。')
            a_dur = stream_info.get('audio_duration')
            if isinstance(a_dur, (int, float)) and math.isfinite(a_dur) and a_dur > 0 and prefix_frames > 0:
                need_sec = prefix_frames / 24.0
                require(float(a_dur) + 0.005 >= need_sec, 'rocm_video_extend_audio_short',
                        f'前续视频片段音轨时长 {float(a_dur):.3f}s 短于前缀 {need_sec:.3f}s，无法覆盖上下文音频；'
                        '请改用 :no-audio 或 --audio none。')
        if prefix_frames > 0 and context_frames > 0:
            window = (_rocm_extend_audio_samples_until(prefix_frames)
                      - _rocm_extend_audio_samples_until(max(0, prefix_frames - context_frames)))
            if window // 800 <= 0:
                require(False, 'rocm_video_extend_audio_short',
                        '前续视频片段音频上下文不足 800 采样（一个 25 ms 编码步）；请改用 :no-audio 或 --audio none。')

    size, w, h = _rocm_video_extend_size(req)
    if not size:
        require(False, 'rocm_video_extend_size',
                '自定义尺寸需填写宽和高（WxH，64–4096，32 的倍数）。' if w <= 0 and h <= 0
                else f'视频续写尺寸须为 32 的倍数且在 64–4096 之间（当前 {w}x{h}）。')

    rows = 0
    if w > 0 and h > 0 and frames > 0:
        rows = ((grid_frames - 5) // 17 * 5 + 2) * (w // 32) * (h // 32) + 2 * ((grid_frames * 5 + 1) // 3)
        require(rows <= 65023, 'rocm_video_rows', '视频序列超过当前引擎容量，请降低尺寸或时长。')
        context_rows = _rocm_extend_context_rows(w, h, context_frames) if context_frames > 0 else 0
        audio_steps = 0
        if audio_context and prefix_frames > 0 and context_frames > 0:
            window = (_rocm_extend_audio_samples_until(prefix_frames)
                      - _rocm_extend_audio_samples_until(max(0, prefix_frames - context_frames)))
            audio_steps = window // 800
        require(1 + rows + context_rows + 2 * audio_steps <= 65535, 'rocm_video_extend_rows',
                f'续写联合序列超过引擎上限 65535 行（目标 {rows} + 上下文 {context_rows} + 音频 {2 * audio_steps}），'
                '请降低尺寸、时长或锚定帧数。')

    require(not (req.extra_args or '').strip(), 'rocm_video_extra', 'ROCm 视频请使用已支持的表单参数。')
    require(preview or (req.prompt or '').strip(), 'rocm_video_prompt', '请输入视频提示词。')
    cfg_val = float(req.cfg if req.cfg is not None else 1.0)
    steps_val = int(req.steps or 0)
    require(0 <= steps_val <= 1000 and math.isfinite(cfg_val) and cfg_val >= 1
            and ((cfg_val > 1) == bool((req.prompt_neg or '').strip())), 'rocm_video_cfg',
            '步数须为 1–1000 或自动。CFG 大于 1 时请填写负向提示词，CFG 为 1 时请留空。')
    crf_val = int(req.crf if req.crf is not None else 16)
    pix_fmt = req.pix_fmt if req.pix_fmt in ('yuv420p', 'yuv444p') else 'yuv420p'
    require(0 <= crf_val <= 51 and req.pix_fmt in ('yuv420p', 'yuv444p'), 'rocm_video_format', '请检查 CRF 和色彩格式。')
    shift = (req.shift or '').strip() or '6/3'
    try:
        sv, sa = map(float, shift.split('/'))
        valid_shift = all(math.isfinite(v) and v > 0 for v in (sv, sa))
    except ValueError:
        valid_shift = False
    require(valid_shift, 'rocm_video_shift', '请填写两项正数偏移，例如 6/3。')
    sampler_in = (req.sampler or '').strip().lower()
    require(sampler_in in ('', 'auto', 'euler'), 'rocm_video_sampling',
            'ROCm 视频续写仅支持 Euler 采样器。')
    require(not (req.knots or '').strip() and (req.spark_mode or 'auto').strip().lower() in ('auto', 'off')
            and (req.window_mode or 'auto').strip().lower() in ('auto', 'off')
            and '||' not in (req.prompt or ''), 'rocm_video_sampling',
            'ROCm 视频续写请关闭自定义 Sigmas、Spark、分窗与 || 分段。')
    require(req.dit_quant in ('auto', 'w4a8', 'int4') and req.vae_dec_quant in ('auto', 'int8')
            and req.cuda_graph in ('off', 'auto')
            and _normalize_text_quant(cfg.get('text_quant') or 'auto') in ('auto', 'int8'),
            'rocm_video_precision', '请选择分组 INT4 底座、INT8 文本塔和 INT8 视频 VAE。')
    gfx11 = str(doc.get('gpu_arch', '')).split(':')[0] == 'gfx1100'
    advertised = caps.get('video_attention')
    attention_modes = [v for v in ('bf16', 'bf16-wmma')
                       if isinstance(advertised, list) and v in advertised]
    def supports(field: str, value: str) -> bool:
        return gfx11 and isinstance(caps.get(field), list) and value in caps[field]
    require(not getattr(req, 'rocm_vae_ck', False) or supports('video_vae_attention', 'ck-int8'),
            'rocm_video_vae_ck', '快速解码需要支持 CK INT8 视频 VAE 的 gfx1100 引擎。')
    attention_modes.extend(v for v in ('ck-int8-tiled', 'ck-sol-tiled') if supports('video_attention', v))
    attention = req.attn_quant or 'auto'
    require(attention == 'auto' or attention in (attention_modes or ['bf16']),
            'rocm_video_attention', '当前引擎不支持所选的视频注意力模式。')

    models = str(cfg.get('models_dir') or '')
    extra_roots = app_attr('_fallback_model_roots', _fallback_model_roots)(cfg, doc)
    scan = app_attr('scan_models_directory', _scan_models_directory)(
        Path(models) if models else None, gpu_cc=0,
        extra_roots=extra_roots,
        tela_version=str(doc.get('tela_version', '')),
    )
    scan = scan if isinstance(scan, dict) else {}
    def select(name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
        if name in ('', 'auto'):
            return records[0] if records else {}
        return next((r for r in records if name in (r.get('filename'), r.get('abs_path'))), {})
    dit = select(req.checkpoint, _rocm_video_dits(scan))
    te = select(req.text_encoder, [x for x in scan.get('available_text_encoders', []) if x.get('precision') == 'int8'])
    catalog = {c['id']: c for c in scan.get('catalog', []) if c.get('installed')}
    require(bool(dit), 'rocm_video_dit', '视频续写需要已安装的 FL2VA 或 Ref2VA 分组 INT4 视频底座，建议选择自动。')
    require(bool(te), 'rocm_video_text', '需要已安装的 Qwen3-VL INT8 文本编码器。')
    require('video_vae_int8' in catalog, 'rocm_video_vae', '需要 INT8 ConvRot 视频 VAE。')
    require(audio == 'none' or 'audio_vae_fp32' in catalog, 'rocm_audio_vae', '有声视频需要 FP32 音频 VAE。')
    tokenizer = _resolve_rocm_tokenizer(models, scan, extra_roots)
    require(bool(tokenizer), 'rocm_video_extend_tokenizer',
            '视频续写需要已安装的 Qwen2.5 tokenizer 目录（需含 vocab.json 与 merges.txt，可放在 models/text_encoders/qwen25_tokenizer 或设置 TELA_TOKENIZER）。')

    def model_spec(item: dict[str, Any]) -> str:
        return str(item.get('abs_path') or item.get('matched_file') or item.get('filename') or 'auto')

    spec_path = clip_raw or '<extend_clip>'
    spec_frames = raw_k if raw_k > 0 else 0
    extend_spec = _rocm_video_extend_spec(spec_path, frames=spec_frames, at=at_val, no_audio=no_audio_flag)
    try:
        parsed_spec = _rocm_extend_parse_spec(extend_spec)
        safe_spec = (parsed_spec['path'] == spec_path and parsed_spec['frames'] == spec_frames
                     and parsed_spec['at'] == at_val and parsed_spec['no_audio'] == no_audio_flag
                     and not parsed_spec['soft'])
    except ValueError:
        safe_spec = False
    if not safe_spec:
        require(False, 'rocm_video_extend_clip',
                f'前续视频片段路径包含无法安全解析的冒号修饰符，请重命名后再续写：{clip_raw}。')

    steps = steps_val or 25
    eff_at = 0 if at_val is None else int(at_val)
    context_end = eff_at if eff_at >= 0 else (frames + eff_at)
    extend_meta: dict[str, Any] = {
        'spec': extend_spec,
        'path': clip_raw,
        'prefix_frames': prefix_frames,
        'known_prefix_frames': prefix_frames,
        'known_prefix_source_range': [0, prefix_frames] if probe_ok else [],
        'context_frames': context_frames,
        'context_source_range': [max(0, prefix_frames - context_frames), prefix_frames]
                               if probe_ok and context_frames > 0 else [],
        'context_timeline_range': [context_end - context_frames, context_end]
                                  if frames > 0 and context_frames > 0 else [],
        'context_end': context_end,
        'at': at_val,
        'delivery_frames': frames,
        'delivery_source_range': [prefix_frames, prefix_frames + frames] if probe_ok and frames > 0 else [],
        'sampling_frames': grid_frames,
        'target_size': [w, h] if w > 0 and h > 0 else [],
        'audio_context': audio_context,
        'no_audio': no_audio_flag,
        'source_has_audio': source_has_audio,
        'audio_output': audio != 'none',
        'device_validated': bool(ve.get('device_validated') is True) if isinstance(ve, dict) else False,
        'default_enabled': bool(ve.get('default_enabled') is True) if isinstance(ve, dict) else False,
        'soft_supported': soft_allowed,
    }
    eff = dict(
        checkpoint=str(dit.get('filename') or 'auto'), ckpt_role=str(dit.get('role') or ''), ckpt_precision='int4',
        attn_quant=(attention if attention != 'auto' else caps.get('video_attention_default', 'bf16')),
        rocm_video_preset='', rocm_lightx_sol=False, rocm_vae_ck=bool(getattr(req, 'rocm_vae_ck', False)),
        rocm_lora_wmma=False, step_cache_alpha=None, lora='none', lora_strength=None, lora_mode='none',
        step_cache='off', step_cache_thresh=None, video_submode='extend', rocm_workflow='EXTEND',
        visual_inputs=0, reference_videos=0, size=size, frames=frames, padded_frames=grid_frames,
        steps=steps, sampler='euler', knots='', audio_arg=audio, cfg=cfg_val, shift=shift,
        use_window=False, vram_budget='', gpu_device=int(doc.get('gpu_device') or 0),
        gpu_count=int(doc.get('gpu_count') or 1),
        extend_spec=extend_spec, extend_clip=clip_raw, extend_frames=raw_k,
        extend_context_frames=context_frames, extend_delivery_frames=frames,
        extend_sampling_frames=grid_frames, extend_prefix_frames=prefix_frames,
        extend_at=at_val, extend_no_audio=no_audio_flag, extend_soft=False,
        extend_audio_context=audio_context,
        extend_device_validated=extend_meta['device_validated'],
        extend_default_enabled=extend_meta['default_enabled'],
        extend_soft_supported=soft_allowed,
        extend=extend_meta,
    )
    summary = (f'ROCm · EXTEND · 交付 {frames} 帧 · 采样 {grid_frames} 帧 · 上下文 {context_frames} 帧'
               f' · 至少 {rows} 行 · Euler {steps} 步 · {audio}'
               + (' · 实机未验证' if not extend_meta['device_validated'] else ''))
    if conflicts:
        eff['vram_budget'] = ''
        return _rocm_video_extend_error_plan(conflicts, eff, summary)

    cmd = [str(_tela_exe()), 'render', *app_attr('_device_cli_flags', _device_cli_flags)(doc, cfg)]
    if models:
        cmd += ['--models', models]
    cmd += ['--checkpoint', model_spec(dit), '--text-encoder', model_spec(te),
            '--video-vae', model_spec(catalog.get('video_vae_int8', {}))]
    if audio == 'generate':
        cmd += ['--audio-vae', model_spec(catalog.get('audio_vae_fp32', {}))]
    if tokenizer:
        cmd += ['--tokenizer', tokenizer]
    cmd += ['--size', size, '--frames', str(frames), '--audio', audio, '--sampler', 'euler',
            '--steps', str(steps), '--shift', shift, '--cfg', f'{cfg_val:g}', '--seed', str(req.seed),
            '--crf', str(crf_val), '--pix-fmt', pix_fmt, '--ffmpeg', str(ffmpeg or 'ffmpeg'),
            '--ffprobe', str(ffprobe or 'ffprobe'), '--prompt', prompt]
    if cfg_val > 1:
        cmd += ['--prompt-neg', negative or '@negative.txt']
    if attention in attention_modes:
        cmd += ['--quant', f'attn={attention}']
    cmd += ['--extend', extend_spec]
    if caps.get('video_preview'):
        cmd += ['--preview', 'on']
    policy = cfg.get('vram_policy', 'auto')
    mode = cfg.get('vram_budget_mode', 'recommended')
    budget = ''
    if mode == 'custom' and cfg.get('vram_budget_custom_gb'):
        budget = _format_vram_budget_gb(float(cfg['vram_budget_custom_gb']))
    elif mode == 'low' or policy == 'low_vram':
        budget = compute_vram_budget_presets(float(doc.get('vram_total_gb') or 0))['low_flag']
    if budget:
        eff['vram_budget'] = budget
        cmd += ['--vram-budget', budget]
    cmd += compute_ram_budget_flags(cfg, spill_dir_supported=False)
    cmd += ['-o', output]
    return {
        'ok': True,
        'cmd': cmd,
        'cmd_display': _format_cmd_display(cmd),
        'effective': eff,
        'vram_plan': {'summary': summary, 'level': 'ok', 'vram_budget': budget},
        'conflicts': conflicts,
        'model_conflicts': [],
        'has_errors': False,
        'has_hard_errors': False,
        'has_warnings': False,
    }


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
    relay_supported = _rocm_relay_upscale_supported(vu)
    up_scales = _rocm_upscale_capability_scales(vu) if relay_supported else []
    ready_scales = [
        scale for scale in (2, 4)
        if vu is not None and relay_supported and scale in up_scales
        and _rocm_relayvsr_checkpoint(scan, scale) is not None
        and _rocm_relayvsr_vae(scan, scale) is not None
    ]
    scan["rocm_upscale_supported_scales"] = up_scales
    scan["rocm_upscale_ready_scales"] = ready_scales
    seed_contract = _rocm_seedvr2_contract(vu)
    seed_supported = seed_contract is not None
    seed_ckpt_rec = _rocm_seedvr2_checkpoint(scan, "3b") if seed_supported else None
    seed_vae_rec = _rocm_seedvr2_vae(scan) if seed_supported else None
    seed_missing: list[str] = []
    if not seed_supported:
        seed_missing.append("capabilities.seedvr2")
    else:
        if seed_ckpt_rec is None:
            seed_missing.append("checkpoint:seedvr2-3b")
        if seed_vae_rec is None:
            seed_missing.append("vae:seedvr2_ema_vae")
    seed_ready = bool(seed_supported and seed_ckpt_rec is not None and seed_vae_rec is not None)
    scan["rocm_seedvr2_supported"] = seed_supported
    scan["rocm_seedvr2_models"] = ["seedvr2-3b"] if seed_supported else []
    scan["rocm_seedvr2_scales"] = list(seed_contract["scales"]) if seed_contract else []
    scan["rocm_seedvr2_quant"] = list(seed_contract["quant"]) if seed_contract else []
    scan["rocm_seedvr2_weights"] = list(seed_contract["weights"]) if seed_contract else []
    scan["rocm_seedvr2_color_fix"] = list(seed_contract["color_fix"]) if seed_contract else []
    scan["rocm_seedvr2_device_validated"] = bool(seed_contract and seed_contract.get("device_validated"))
    scan["rocm_seedvr2_missing"] = seed_missing
    scan["rocm_seedvr2_ready"] = seed_ready
    scan["ready_for_seedvr2_3b"] = seed_ready
    scan["ready_for_seedvr2_7b"] = False
    seed_image_contract = _rocm_seedvr2_image_contract(vu)
    seed_image_supported = seed_image_contract is not None
    seed_image_missing: list[str] = []
    if not seed_image_supported:
        seed_image_missing.append("capabilities.seedvr2_image")
    else:
        if seed_ckpt_rec is None:
            seed_image_missing.append("checkpoint:seedvr2-3b")
        if seed_vae_rec is None:
            seed_image_missing.append("vae:seedvr2_ema_vae")
    seed_image_ready = bool(seed_image_supported and not seed_image_missing)
    scan["rocm_seedvr2_image_supported"] = seed_image_supported
    scan["rocm_seedvr2_image_formats"] = list(seed_image_contract["formats"]) if seed_image_contract else []
    scan["rocm_seedvr2_image_modes"] = (
        ["x2"] if seed_image_contract and 2 in seed_image_contract["modes"] else []
    )
    scan["rocm_seedvr2_image_modifiers"] = (
        list(seed_image_contract["modifiers"]) if seed_image_contract else []
    )
    scan["rocm_seedvr2_image_device_validated"] = bool(
        seed_image_contract and seed_image_contract.get("device_validated")
    )
    scan["rocm_seedvr2_image_missing"] = seed_image_missing
    scan["rocm_seedvr2_image_ready"] = seed_image_ready
    scan["ready_for_seedvr2_3b_image"] = seed_image_ready
    # Chained video generation + pixel upscaling (single native `--upscaler`).
    vu_raw = caps.get("video_upscale") if isinstance(caps, dict) else None
    chained_contract = _rocm_video_chained_contract(vu_raw)
    chained_supported = chained_contract is not None
    chained_models = list(chained_contract["models"]) if chained_contract else []
    chained_upscalers = (
        {m: list(sc) for m, sc in chained_contract["upscalers"].items()}
        if chained_contract else {}
    )
    chained_scales = sorted({sc for scs in chained_upscalers.values() for sc in scs})
    chained_routes = list(chained_contract["routes"]) if chained_contract else []
    installed_ids = {c.get("id") for c in scan.get("catalog", []) or [] if c.get("installed")}
    chained_common_missing: list[str] = []
    if not chained_supported:
        chained_common_missing.append("capabilities.chained")
    else:
        if not (caps.get("video") and caps.get("text_to_video")):
            chained_common_missing.append("capabilities.video")
        if not text:
            chained_common_missing.append("text_encoder")
        if not _rocm_video_dits(scan):
            chained_common_missing.append("video_dit_int4")
        if "video_vae_int8" not in installed_ids:
            chained_common_missing.append("video_vae_int8")
    chained_ready_scales_by_model: dict[str, list[int]] = {}
    chained_ready_models: list[str] = []
    chained_missing = list(chained_common_missing)
    for model in chained_models:
        model_scales = chained_upscalers.get(model, [])
        ready_model_scales: list[int] = []
        model_missing: list[str] = []
        if model == "relayvsr":
            for sc in model_scales:
                if (_rocm_relayvsr_checkpoint(scan, sc) is None
                        or _rocm_relayvsr_vae(scan, sc) is None):
                    model_missing.append(f"checkpoint:relayvsr-x{sc}")
                else:
                    ready_model_scales.append(sc)
        elif model == "seedvr2-3b":
            if seed_ckpt_rec is None:
                model_missing.append("checkpoint:seedvr2-3b")
            if seed_vae_rec is None:
                model_missing.append("vae:seedvr2_ema_vae")
            if not model_missing:
                ready_model_scales.extend(model_scales)
        if chained_common_missing:
            model_missing = list(chained_common_missing) + model_missing
        chained_ready_scales_by_model[model] = ready_model_scales if not model_missing else []
        if not model_missing and ready_model_scales:
            chained_ready_models.append(model)
        if model_missing:
            for token in model_missing:
                if token not in chained_missing:
                    chained_missing.append(token)
    chained_ready_scales = sorted({
        sc for scales in chained_ready_scales_by_model.values() for sc in scales
    })
    chained_ready = bool(chained_supported and not chained_common_missing and chained_ready_models)
    scan["rocm_video_chained_supported"] = chained_supported
    scan["rocm_video_chained_models"] = chained_models
    scan["rocm_video_chained_upscalers"] = chained_upscalers
    scan["rocm_video_chained_scales"] = chained_scales
    scan["rocm_video_chained_routes"] = chained_routes
    scan["rocm_video_chained_audio"] = str(chained_contract.get("audio") or "") if chained_contract else ""
    scan["rocm_video_chained_intermediate_lossy"] = bool(
        chained_contract.get("intermediate_lossy")) if chained_contract else False
    scan["rocm_video_chained_device_validated"] = bool(
        chained_contract.get("device_validated")) if chained_contract else False
    scan["rocm_seedvr2_chained"] = bool("seedvr2-3b" in chained_models)
    scan["rocm_video_chained_ready"] = chained_ready
    scan["rocm_video_chained_ready_models"] = chained_ready_models
    scan["rocm_video_chained_ready_scales"] = chained_ready_scales
    scan["rocm_video_chained_ready_scales_by_model"] = chained_ready_scales_by_model
    scan["rocm_video_chained_missing"] = chained_missing
    scan["ready_for_video_chained"] = chained_ready
    relay_image_contract = _rocm_relayvsr_image_contract(vu)
    relay_image_supported = relay_image_contract is not None and _rocm_relayvsr_image_route_supported(vu)
    relay_image_missing: list[str] = []
    relay_image_ready_modes: list[int] = []
    if not relay_image_supported:
        relay_image_missing.append("capabilities.relayvsr_image")
        if relay_image_contract is not None and not _rocm_relayvsr_image_route_supported(vu):
            relay_image_missing.append("video_upscale.models:relayvsr")
    else:
        for mode in relay_image_contract["modes"]:
            if _rocm_relayvsr_checkpoint(scan, mode) is None:
                relay_image_missing.append(f"checkpoint:relayvsr-x{mode}")
            if _rocm_relayvsr_vae(scan, mode) is None:
                relay_image_missing.append(f"vae:relayvsr-x{mode}")
            if (
                _rocm_relayvsr_checkpoint(scan, mode) is not None
                and _rocm_relayvsr_vae(scan, mode) is not None
            ):
                relay_image_ready_modes.append(mode)
    relay_image_ready = bool(relay_image_supported and relay_image_ready_modes)
    scan["rocm_relayvsr_image_supported"] = relay_image_supported
    scan["rocm_relayvsr_image_formats"] = (
        list(relay_image_contract["formats"]) if relay_image_supported else []
    )
    scan["rocm_relayvsr_image_modes"] = (
        [f"x{mode}" for mode in relay_image_contract["modes"]] if relay_image_supported else []
    )
    scan["rocm_relayvsr_image_scales"] = (
        list(relay_image_contract["modes"]) if relay_image_supported else []
    )
    scan["rocm_relayvsr_image_modifiers"] = (
        list(relay_image_contract["modifiers"]) if relay_image_supported else []
    )
    scan["rocm_relayvsr_image_device_validated"] = bool(
        relay_image_contract and relay_image_contract.get("device_validated")
    )
    scan["rocm_relayvsr_image_missing"] = relay_image_missing
    scan["rocm_relayvsr_image_ready_scales"] = relay_image_ready_modes
    scan["rocm_relayvsr_image_ready"] = relay_image_ready
    scan["relayvsr_image_ready"] = relay_image_ready
    scan["ready_for_relayvsr_image"] = relay_image_ready
    scan["ready_for_upscale"] = bool(ready_scales or seed_ready or relay_image_ready)
    inpaint_supported = _rocm_video_inpaint_supported(caps, gpu_arch)
    inpaint_missing: list[str] = []
    if inpaint_supported:
        if not text:
            inpaint_missing.append("text_encoder")
        if not _rocm_video_dits(scan):
            inpaint_missing.append("video_dit_int4")
        if not any(c.get("id") == "video_vae_int8" and c.get("installed") for c in scan.get("catalog", [])):
            inpaint_missing.append("video_vae_int8")
    scan["rocm_video_inpaint_supported"] = inpaint_supported
    scan["rocm_video_inpaint_missing"] = inpaint_missing
    scan["rocm_video_inpaint_audio_vae_ready"] = any(
        c.get("id") == "audio_vae_fp32" and c.get("installed") for c in scan.get("catalog", []))
    scan["rocm_video_inpaint_ready"] = bool(inpaint_supported and not inpaint_missing)
    inpaint_facefix_supported = _rocm_video_inpaint_facefix_supported(caps, gpu_arch)
    inpaint_facefix_contract = _rocm_video_inpaint_facefix_contract(caps)
    inpaint_facefix_missing = list(inpaint_missing) if inpaint_facefix_supported else []
    scan["rocm_video_inpaint_facefix_supported"] = inpaint_facefix_supported
    scan["rocm_video_inpaint_facefix_missing"] = inpaint_facefix_missing
    scan["rocm_video_inpaint_facefix_ready"] = bool(inpaint_facefix_supported and not inpaint_facefix_missing)
    scan["rocm_video_inpaint_facefix_min_mp"] = inpaint_facefix_contract["min_mp"]
    scan["rocm_video_inpaint_facefix_spatial_multiple"] = inpaint_facefix_contract["spatial_multiple"]
    scan["rocm_video_inpaint_facefix_explicit_megapixels"] = False
    scan["rocm_video_inpaint_facefix_device_validated"] = inpaint_facefix_contract["device_validated"]
    lu_contract = _rocm_latent_upscaler_contract(caps)
    lu_supported = bool(lu_contract and lu_contract.get("modes"))
    lu_models = scan.get("available_latent_upscalers") or []
    scan["rocm_latent_upscaler_supported"] = lu_supported
    scan["rocm_latent_upscaler_modes"] = list(lu_contract["modes"]) if lu_supported else []
    scan["rocm_latent_upscaler_ready"] = bool(lu_supported and lu_models)
    if "available_latent_upscalers" in scan:
        scan["ready_for_latent_upscaler"] = bool(lu_supported and lu_models)
    rm_contract = _rocm_refmod_contract(caps)
    rm_available = [r for r in (scan.get("available_refmods") or []) if isinstance(r, dict)]
    rm_visual_available = [r for r in rm_available if r.get("has_visual", True)]
    rm_video_vae_ok = any(c.get("id") == "video_vae_int8" and c.get("installed")
                          for c in scan.get("catalog", []) or [])
    rm_missing: list[str] = []
    if not rm_contract["declared"]:
        rm_missing.append("capabilities.refmod")
    elif not rm_contract["render"]:
        rm_missing.append("capabilities.refmod_render")
    else:
        if not (caps.get("video") and caps.get("text_to_video")):
            rm_missing.append("capabilities.video")
        if not text:
            rm_missing.append("text_encoder")
        if not _rocm_video_dits(scan):
            rm_missing.append("video_dit_int4")
        if not rm_video_vae_ok:
            rm_missing.append("video_vae_int8")
    rm_build_missing: list[str] = []
    if not rm_contract["declared"]:
        rm_build_missing.append("capabilities.refmod")
    elif not rm_contract["build"]:
        rm_build_missing.append("capabilities.refmod_build")
    elif not rm_video_vae_ok:
        rm_build_missing.append("video_vae_int8")
    scan["rocm_refmod_capability"] = {
        "refmod": bool(rm_contract["declared"]),
        "refmod_build": bool(rm_contract["build"]),
        "refmod_render": bool(rm_contract["render"]),
        "refmod_visual": bool(rm_contract["visual"]),
        "refmod_audio": bool(rm_contract["audio"]),
        "refmod_device_validated": bool(rm_contract["device_validated"]),
        "refmod_formats": list(rm_contract["formats"]),
        "refmod_dtypes": list(rm_contract["dtypes"]),
        "refmod_max_copies": int(rm_contract["max_copies"]),
        "refmod_max_bundle_members": int(rm_contract["max_bundle_members"]),
        "refmod_folder": str(rm_contract["folder"]),
        "refmod_supported_routes": list(rm_contract["supported_routes"]),
        "refmod_rejected_routes": list(rm_contract["rejected_routes"]),
        "refmod_cli": str(rm_contract["build_cli"]),
        "refmod_render_cli": str(rm_contract["render_cli"]),
    }
    scan["rocm_refmod_supported"] = bool(rm_contract["declared"])
    scan["rocm_refmod_build_supported"] = bool(rm_contract["build"])
    scan["rocm_refmod_render_supported"] = bool(rm_contract["render"])
    scan["rocm_refmod_visual"] = bool(rm_contract["visual"])
    scan["rocm_refmod_audio"] = bool(rm_contract["audio"])
    scan["rocm_refmod_device_validated"] = bool(rm_contract["device_validated"])
    scan["rocm_refmod_formats"] = list(rm_contract["formats"])
    scan["rocm_refmod_dtypes"] = list(rm_contract["dtypes"])
    scan["rocm_refmod_max_copies"] = int(rm_contract["max_copies"])
    scan["rocm_refmod_max_bundle_members"] = int(rm_contract["max_bundle_members"])
    scan["rocm_refmod_folder"] = str(rm_contract["folder"])
    scan["rocm_refmod_supported_routes"] = list(rm_contract["supported_routes"])
    scan["rocm_refmod_rejected_routes"] = list(rm_contract["rejected_routes"])
    scan["rocm_refmod_available"] = [str(r.get("name") or "") for r in rm_visual_available if r.get("name")]
    scan["rocm_refmod_missing"] = rm_missing
    scan["rocm_refmod_ready"] = bool(rm_contract["render"] and not rm_missing)
    scan["rocm_refmod_build_missing"] = rm_build_missing
    scan["rocm_refmod_build_ready"] = bool(rm_contract["build"] and not rm_build_missing)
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
    # `--preview` belongs to the render stage only, and only after the engine
    # declares the video HUD contract.  Old engines must never receive an
    # unknown flag; check/timing stay untouched and inherited from stage=check.
    preview_cli = _rocm_preview_cli_mode(cfg) if caps.get("video_hud_v1") is True else ""
    cmd_preview = preview_cli if (not is_preview and preview_cli) else ""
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
    if cmd_preview:
        cmd += ["--preview", cmd_preview]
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
        "preview": preview_cli,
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
