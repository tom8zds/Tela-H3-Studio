# -*- coding: utf-8 -*-
"""Task runtime manager, live HUD ANSI parser, and elapsed-time formatting."""

from __future__ import annotations

from collections import deque
import datetime
import io
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
from typing import Any

from fastapi import HTTPException

from studio.core.context import (
    ANSI_RE,
    BEST_TELA_VERSION,
    BIN_DIR,
    DEBUG_LOG_FILE,
    HUD_DOWN_RE,
    HUD_EL,
    HUD_HIDE_CURSOR,
    HUD_SHOW_CURSOR,
    HUD_UP_RE,
    ROOT_DIR,
    STUDIO_VERSION,
    app_attr,
)
from studio.core.hardware_doctor import inject_nvidia_cuda_paths


def fmt_elapsed(sec: float) -> str:
    """Formats elapsed duration in seconds cleanly (e.g. 48.2 秒 / 5 分 12 秒 / 1 小时 04 分)."""
    try:
        sec = max(0.0, float(sec))
    except (TypeError, ValueError):
        return "-"
    if sec < 60:
        return f"{sec:.1f} 秒"
    total = int(round(sec))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} 小时 {m:02d} 分"
    return f"{m} 分 {s:02d} 秒"


class TelaHudParser:
    """Stateful virtual-screen ANSI HUD parser for sfumato-ai/tela `--preview on`.

    Handles full-frame redraws (`\\x1b[NA\\r` + N lines), in-place single-row patches
    (`\\x1b[NA\\r<row>\\x1b[NB\\r` emitted by tela v0.4.x preview.cpp), Windows CRLF
    (`\\r\\n`) vs Unix LF (`\\n`) line endings, cursor hide/show delimiters
    (`\\x1b[?25l` / `\\x1b[?25h`), and pre-HUD single-line status updates (`\\r...\\x1b[K`),
    without swallowing normal log lines or wiping HUD rows.
    """

    def __init__(
        self,
        on_hud: Any,
        on_status: Any,
        on_log: Any,
        *,
        emit_interval: float = 0.08,
    ) -> None:
        self.on_hud = on_hud
        self.on_status = on_status
        self.on_log = on_log
        self.emit_interval = emit_interval
        self.in_hud = False
        self.rows: list[str] = []
        self.cursor = 0
        self.buf = ""
        self.last_emit = 0.0
        self._dirty = False
        self._cr_wrote_row = False
        self._pending_cr_log = ""
        self._expected_rows = 0
        self._redraw_prefix_rows = 0

    def _write_row(self, row: str, *, advance: bool) -> None:
        if self.cursor < 0:
            self.cursor = 0
        while len(self.rows) < self.cursor:
            self.rows.append("")
        if self.cursor < len(self.rows):
            self.rows[self.cursor] = row
        else:
            self.rows.append(row)
        if advance:
            self.cursor += 1
        self._dirty = True

    def _maybe_emit(self, *, force: bool = False) -> None:
        if not self._dirty or not self.rows:
            return
        now = time.monotonic()
        if self._expected_rows > 0:
            # The original engine redraws a fixed N-row frame (`ESC[NA\r` + N
            # rows).  Only broadcast once the frame is complete so a redraw is
            # one HUD update, not N partial frames.  A long mid-frame stall
            # still flushes at the normal interval.
            frame_done = self.cursor >= self._expected_rows
            if not (force or frame_done or (now - self.last_emit) >= self.emit_interval):
                return
            if frame_done and len(self.rows) > self._expected_rows:
                del self.rows[self._expected_rows:]
        elif not (force or self.cursor >= len(self.rows) or (now - self.last_emit) >= self.emit_interval):
            return
        self.on_hud(list(self.rows))
        self.last_emit = now
        self._dirty = False

    def _enter_hud(self) -> None:
        self.in_hud = True
        self.rows = []
        self.cursor = 0
        self._dirty = False
        self._cr_wrote_row = False
        self._pending_cr_log = ""
        self._expected_rows = 0
        self._redraw_prefix_rows = 0
        self.on_status("")

    def _exit_hud(self) -> None:
        self._maybe_emit(force=True)
        self.in_hud = False
        self._cr_wrote_row = False
        self._expected_rows = 0
        self._redraw_prefix_rows = 0
        self.on_status("")

    def feed_char(self, ch: str) -> None:
        if ch == "\n":
            line = self.buf
            self.buf = ""
            pending_log = self._pending_cr_log
            self._pending_cr_log = ""
            cr_wrote = self._cr_wrote_row
            self._cr_wrote_row = False

            # Rust VideoHud forwards an ordinary stderr log over a drawn HUD
            # with `ESC[NA\r ESC[J <log>\n ESC[?25l <redrawn frame>`.  Preserve
            # the log line as a normal log instead of swallowing it as a row;
            # the following cursor-hide + rows repopulate the HUD frame.
            clear_down = _HUD_CLEAR_DOWN_RE.search(line)
            if clear_down and self.in_hud:
                log_text = _HUD_CLEAR_DOWN_RE.sub("", line, count=1)
                log_text = log_text.replace(HUD_EL, "").rstrip("\r")
                if log_text.strip():
                    self.on_log(log_text, preserve_ansi=True)
                return

            if HUD_HIDE_CURSOR in line:
                self._enter_hud()
                line = line.replace(HUD_HIDE_CURSOR, "")
                cr_wrote = False
            m_up = HUD_UP_RE.search(line)
            if m_up:
                if not self.in_hud:
                    self.in_hud = True
                    self.on_status("")
                self.cursor = max(0, self.cursor - int(m_up.group(1)))
                line = HUD_UP_RE.sub("", line).lstrip("\r")
                cr_wrote = False
                if not line:
                    return
            has_show = HUD_SHOW_CURSOR in line
            if has_show:
                line = line.replace(HUD_SHOW_CURSOR, "")
            if self.in_hud:
                row = line.replace(HUD_EL, "").rstrip("\r")
                if (not cr_wrote and row and not any("▀" in r for r in self.rows)
                        and "\x1b[" not in row and _LEGACY_TEXT_RE.search(row)):
                    # Older wrappers sometimes wrapped plain-text swap logs in
                    # cursor hide/show.  Preserve each line as a normal log
                    # instead of swallowing it as an ANSI preview frame.
                    self.on_log(row, preserve_ansi=True)
                    if has_show:
                        self._exit_hud()
                    return
                if self._redraw_prefix_rows and (cr_wrote or row or not has_show):
                    # A full-frame redraw prefix is followed by N newline-terminated
                    # rows; a v0.4.x in-place patch never advances rows.
                    self._expected_rows = self._redraw_prefix_rows
                    self._redraw_prefix_rows = 0
                if cr_wrote and not row:
                    # Windows CRLF (`<row>\r\n`): `\r` already wrote this row; `\n` only advances cursor
                    self.cursor += 1
                elif row or not has_show:
                    self._write_row(row, advance=True)
                self._maybe_emit(force=has_show)
            else:
                if not line and pending_log:
                    line = pending_log
                clean_chunk = line.replace(HUD_EL, "").rstrip("\r")
                if clean_chunk.strip():
                    self.on_log(clean_chunk, preserve_ansi=True)
            if has_show:
                self._exit_hud()
            return

        if ch == "\r":
            seg = self.buf
            self.buf = ""
            self._cr_wrote_row = False
            self._pending_cr_log = ""
            if HUD_HIDE_CURSOR in seg:
                self._enter_hud()
                seg = seg.replace(HUD_HIDE_CURSOR, "")
            has_show = HUD_SHOW_CURSOR in seg
            if has_show:
                seg = seg.replace(HUD_SHOW_CURSOR, "")

            # In-place single-row patch: \x1b[NA\r<content>\x1b[NB\r
            m_up = HUD_UP_RE.search(seg)
            m_down = HUD_DOWN_RE.search(seg)
            if m_up and not m_down:
                if not self.in_hud:
                    self.in_hud = True
                    self.on_status("")
                up_rows = int(m_up.group(1))
                self.cursor = max(0, self.cursor - up_rows)
                rest = HUD_UP_RE.sub("", seg).replace(HUD_EL, "")
                if rest:
                    self._write_row(rest, advance=False)
                    self._cr_wrote_row = True
                    self._maybe_emit(force=True)
                else:
                    # Possible full-frame redraw prefix (`ESC[NA\r`).  Defer the
                    # height until newline-terminated rows arrive so v0.4.x row
                    # patches (`ESC[1A\r...ESC[1B\r`) are not treated as 1-row frames.
                    self._redraw_prefix_rows = up_rows
            elif m_down and self.in_hud:
                self._redraw_prefix_rows = 0
                if m_up:
                    self.cursor = max(0, self.cursor - int(m_up.group(1)))
                    seg = HUD_UP_RE.sub("", seg)
                    m_down = HUD_DOWN_RE.search(seg)
                before = seg[: m_down.start()] if m_down else seg
                row = before.replace(HUD_EL, "")
                if row:
                    self._write_row(row, advance=False)
                if m_down:
                    self.cursor = min(len(self.rows), self.cursor + int(m_down.group(1)))
                self._maybe_emit(force=True)
            elif self.in_hud:
                has_el = HUD_EL in seg
                row = seg.replace(HUD_EL, "")
                if row or has_el:
                    self._write_row(row, advance=False)
                    self._cr_wrote_row = True
                    self._maybe_emit(force=False)
            elif HUD_EL in seg:
                status_txt = seg.replace(HUD_EL, "")
                self.on_status(status_txt if status_txt.strip() else "")
            elif seg.strip():
                # Defer non-HUD text before `\r`: if followed by `\n` (Windows CRLF), emit as normal log
                self._pending_cr_log = seg

            if has_show:
                self._exit_hud()
            return

        # Any regular character cancels a pending CRLF continuation
        self._cr_wrote_row = False
        self._pending_cr_log = ""
        self.buf += ch
        if self.buf.endswith(HUD_HIDE_CURSOR):
            self.buf = self.buf[: -len(HUD_HIDE_CURSOR)]
            redraw_rows = self._redraw_prefix_rows if self.in_hud else 0
            self._enter_hud()
            if redraw_rows:
                # The redraw body after an interleaved log line has no
                # `ESC[NA\r` prefix of its own; keep the height so it still
                # broadcasts once as a complete frame.
                self._expected_rows = redraw_rows
        elif self.buf.endswith(HUD_SHOW_CURSOR):
            prefix = self.buf[: -len(HUD_SHOW_CURSOR)].replace(HUD_EL, "")
            self.buf = ""
            if self.in_hud and prefix:
                self._write_row(prefix, advance=True)
            self._exit_hud()
        elif not self.in_hud and self.buf.endswith(HUD_EL):
            status_txt = self.buf[: -len(HUD_EL)]
            self.on_status(status_txt if status_txt.strip() else "")
            self.buf = ""

    def feed(self, text: str) -> None:
        for ch in text:
            self.feed_char(ch)

    def flush(self) -> None:
        rem = self.buf or self._pending_cr_log
        self.buf = ""
        self._pending_cr_log = ""
        self._cr_wrote_row = False
        if rem.strip():
            if self.in_hud:
                self._write_row(rem.replace(HUD_EL, ""), advance=True)
            else:
                self.on_log(rem.replace(HUD_EL, ""), preserve_ansi=True)
        self._maybe_emit(force=True)


_HUD_CLEAR_DOWN_RE = re.compile(r"\x1b\[[0-2]?J")
_HUD_MILESTONE_RE = re.compile(
    r"\b(step\s+\d+/\d+|swap\s+\d+/\d+|block\s+\d+/\d+|done\s+\d+/\d+|encode|decode|calibrate|loading)\b",
    re.IGNORECASE,
)


_LEGACY_TEXT_RE = re.compile(
    r"(?:\b(?:Swap|Edit|Ref2VA)\s+\d+\s*/\s*\d+\b"
    r"|\bVideo\s+DiT\b[^\n]*\bblocks?\b"
    r"|\bblock\s+\d+\s*/\s*\d+\b)",
    re.IGNORECASE,
)
_HUD_STAGE_RE = re.compile(
    r"\b(calibrate|encode|decode|step\s+(\d+)\s*/\s*(\d+)|done\s+(\d+)\s*/\s*(\d+))\b",
    re.IGNORECASE,
)
_LEGACY_NOTICE = "旧版引擎纯文本进度（无实时 HUD/采样预览；无测速，不显示 ETA；完成以退出码与成片校验为准）。"
_LEGACY_PROGRESS_PREFIX = "旧版纯文本进度（无 HUD/预览/测速/ETA）："


def _plain_hud_text(raw: str) -> str:
    return ANSI_RE.sub("", str(raw or "")).replace("▀", "").strip()


def _clean_hud_text(plain: str) -> str:
    cleaned = re.sub(r"[·░▒▓█]+", " ", str(plain or ""))
    return " ".join(cleaned.split())


def _split_hud_timing(tail: str) -> tuple[str, str | None]:
    """Split a HUD timing tail into elapsed part and remaining-time part.

    Both the original Rust HUD (`8.0 s/~29s left`, `2.2 s`) and the legacy
    preview (`8.0 s / ~29 s`) are accepted.  The remaining-time value is the
    estimated sampling time left, never total job wall-clock time.
    """
    split = re.search(r"/\s*~", tail)
    if not split:
        return tail, None
    return tail[: split.start()], tail[split.end():]


def _format_hud_summary(meta: dict[str, Any]) -> str:
    stage = str(meta.get("stage") or "")
    parts: list[str] = []
    if stage == "sample":
        if meta.get("step") is not None and meta.get("steps"):
            label = f"采样 step {meta['step']}/{meta['steps']}"
            if meta.get("percent") is not None:
                label += f" {int(meta['percent'])}%"
            parts.append(label)
        else:
            parts.append("采样")
    elif stage == "done":
        if meta.get("step") is not None and meta.get("steps"):
            parts.append(f"阶段完成 done {meta['step']}/{meta['steps']}")
        else:
            parts.append("阶段完成")
    elif stage == "encode":
        parts.append("编码")
    elif stage == "decode":
        parts.append("解码")
    elif stage == "calibrate":
        if meta.get("block") is not None and meta.get("blocks"):
            parts.append(f"加载 {meta['block']}/{meta['blocks']} blocks")
        else:
            parts.append("加载")
    elif stage == "loading":
        if meta.get("block") is not None and meta.get("blocks"):
            parts.append(f"加载 {meta['block']}/{meta['blocks']} blocks")
        else:
            parts.append("加载")
    if meta.get("speed_s_per_step") is not None:
        parts.append(f"{float(meta['speed_s_per_step']):.1f} s/step")
    if meta.get("elapsed_s") is not None:
        parts.append(f"已用 {float(meta['elapsed_s']):.1f} s")
    if meta.get("eta_s") is not None:
        prefix = "预计采样" if stage == "sample" else "预计"
        parts.append(f"{prefix} ~{float(meta['eta_s']):.0f} s")
    return " · ".join(parts)


def _parse_tela_hud(lines: list[str]) -> dict[str, Any] | None:
    """Parse the original 5-line HUD embedded in half-block preview rows.

    Returns structured progress (stage/step/block/speed/elapsed/ETA/VRAM/resident
    and preview presence) only when the original HUD signature is present, so
    legacy v0.4.x / plain-text progress keeps its existing behaviour.
    """
    if not isinstance(lines, (list, tuple)) or not lines:
        return None
    plain_rows: list[str] = []
    preview_present = False
    has_bar = False
    for raw in lines:
        raw_s = str(raw or "")
        if "▀" in raw_s:
            preview_present = True
        plain = _plain_hud_text(raw_s)
        if plain:
            plain_rows.append(plain)
            if any(c in plain for c in "░▒▓█"):
                has_bar = True
    if not plain_rows:
        return None

    stage_plain = ""
    for plain in plain_rows:
        if any(c in plain for c in "░▒▓█") and _HUD_STAGE_RE.search(plain):
            stage_plain = plain
            break
    tela_line = next((p for p in plain_rows if re.search(r"\btela\b.*\bMP\b", p, re.I)), "")
    vram_line = next((p for p in plain_rows if re.search(r"\bvram\b.*\bGB\b", p, re.I)), "")
    compute_line = next((p for p in plain_rows if re.search(r"\bcompute\b", p, re.I)), "")
    out_line = next((p for p in plain_rows if re.search(r"(?:→|✓).*\(enc\b", p)), "")
    if not stage_plain:
        for plain in plain_rows:
            if _HUD_STAGE_RE.search(plain) and (tela_line or vram_line or compute_line or out_line):
                stage_plain = plain
                break
    if not (stage_plain or (has_bar and (vram_line or compute_line or out_line or tela_line))):
        return None

    meta: dict[str, Any] = {
        "kind": "tela_hud",
        "preview": bool(preview_present),
        "legacy_limited": False,
        "stage": "",
        "step": None,
        "steps": None,
        "percent": None,
        "block": None,
        "blocks": None,
        "speed_s_per_step": None,
        "elapsed_s": None,
        "eta_s": None,
        "vram_used_gb": None,
        "vram_total_gb": None,
        "resident_blocks": None,
        "total_blocks": None,
        "bar_fraction": None,
        "output": "",
    }
    if stage_plain:
        m = _HUD_STAGE_RE.search(stage_plain)
        if m:
            token = m.group(1).lower()
            if token.startswith("step"):
                meta["stage"] = "sample"
                meta["step"] = int(m.group(2))
                meta["steps"] = int(m.group(3))
            elif token.startswith("done"):
                meta["stage"] = "done"
                meta["step"] = int(m.group(4))
                meta["steps"] = int(m.group(5))
            else:
                meta["stage"] = token
            tail = stage_plain[m.end():]
            if meta["stage"] == "calibrate":
                bm = re.search(r"\b(\d+)\s*/\s*(\d+)\b", tail)
                if bm:
                    meta["block"] = int(bm.group(1))
                    meta["blocks"] = int(bm.group(2))
            time_part, eta_part = _split_hud_timing(tail)
            tm = re.search(r"\b(\d+(?:\.\d+)?)\s*s\b", time_part)
            if tm:
                meta["elapsed_s"] = float(tm.group(1))
            if eta_part is not None:
                em = re.search(r"(\d+(?:\.\d+)?)\s*s\b", eta_part)
                if em:
                    meta["eta_s"] = float(em.group(1))
            pm = re.search(r"(?<!\d)(\d{1,3})\s*%", time_part)
            if pm and int(pm.group(1)) <= 100:
                meta["percent"] = int(pm.group(1))
            elif meta["stage"] == "sample" and meta["steps"]:
                meta["percent"] = (int(meta["step"]) * 100) // int(meta["steps"])
            elif meta["stage"] == "done":
                meta["percent"] = 100
            bar_tail = time_part[: tm.start()] if tm else time_part
            if meta["percent"] is not None:
                meta["bar_fraction"] = round(meta["percent"] / 100.0, 4)
            else:
                glyphs = [c for c in bar_tail if c in "·░▒▓█"]
                if glyphs:
                    lvl = {"·": 0.0, "░": 0.25, "▒": 0.5, "▓": 0.75, "█": 1.0}
                    meta["bar_fraction"] = round(sum(lvl[c] for c in glyphs) / len(glyphs), 4)
    if compute_line:
        cm = _clean_hud_text(compute_line)
        sm = re.search(r"(\d+(?:\.\d+)?)\s*s/step\b", cm)
        if sm:
            meta["speed_s_per_step"] = float(sm.group(1))
        mode = re.search(r"\b(dense|spark\s+\d+%)", cm, re.I)
        if mode:
            meta["compute_mode"] = " ".join(mode.group(1).split())
        tops = re.search(r"(\d+(?:\.\d+)?)\s*TOPS", cm, re.I)
        if tops:
            meta["tops"] = float(tops.group(1))
    if vram_line:
        vm = _clean_hud_text(vram_line)
        m = re.search(r"\bvram\s+(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*GB", vm, re.I)
        if m:
            meta["vram_used_gb"] = float(m.group(1))
            meta["vram_total_gb"] = float(m.group(2))
        rm = re.search(r"\b(\d+)\s*/\s*(\d+)\s+res\b", vm, re.I)
        if rm:
            meta["resident_blocks"] = int(rm.group(1))
            meta["total_blocks"] = int(rm.group(2))
        ring = re.search(r"\bring\s+(.+)$", vm, re.I)
        if ring:
            meta["ring"] = ring.group(1).strip()
    if out_line:
        om = _clean_hud_text(out_line)
        m = re.search(r"(?:→|✓)\s*([^\s(]+)", om)
        if m:
            meta["output"] = m.group(1)
        meta["done_marker"] = "✓" in om
    if tela_line:
        meta["engine_line"] = _clean_hud_text(tela_line)
    if stage_plain:
        meta["stage_line"] = _clean_hud_text(stage_plain)
    meta["summary"] = _format_hud_summary(meta)
    return meta


def _parse_status_hud(plain: str) -> dict[str, Any] | None:
    """Parse the original single-line calibrate/loading status (`\\r...\\x1b[K`)."""
    m = re.search(r"\b(loading|calibrate)\b", plain, re.I)
    if not m:
        return None
    verb = m.group(1).lower()
    meta: dict[str, Any] = {
        "kind": "tela_hud",
        "preview": False,
        "legacy_limited": False,
        "stage": "calibrate" if verb == "calibrate" else "loading",
        "step": None,
        "steps": None,
        "percent": None,
        "block": None,
        "blocks": None,
        "speed_s_per_step": None,
        "elapsed_s": None,
        "eta_s": None,
        "bar_fraction": None,
        "summary": "",
    }
    tail = plain[m.end():]
    bm = re.search(r"\b(\d+)\s*/\s*(\d+)\b", tail)
    if bm:
        meta["block"] = int(bm.group(1))
        meta["blocks"] = int(bm.group(2))
    time_part, eta_part = _split_hud_timing(tail)
    tm = re.search(r"\b(\d+(?:\.\d+)?)\s*s\b", time_part)
    if tm:
        meta["elapsed_s"] = float(tm.group(1))
    if eta_part is not None:
        em = re.search(r"(\d+(?:\.\d+)?)\s*s\b", eta_part)
        if em:
            meta["eta_s"] = float(em.group(1))
    meta["summary"] = _format_hud_summary(meta)
    return meta


def _legacy_progress_summary(plain: str) -> str:
    clean = _clean_hud_text(plain)
    return (_LEGACY_PROGRESS_PREFIX + clean)[:140]


def _rocm_video_profile(line: str) -> dict[str, Any]:
    """Keep only performance data from one native render, never raw command lines or paths."""
    prefix = 'TELA_VIDEO_PROFILE_V1 '
    if not line.startswith(prefix) or len(line) > 65536:
        return {}
    try:
        raw = json.loads(line[len(prefix):])
    except (ValueError, RecursionError):
        return {}
    if not isinstance(raw, dict) or raw.get('block_trace') is not False:
        return {}
    counts = ('frames', 'padded_frames', 'steps', 'actual_nfe', 'rows', 'tile_rows',
              'resident_limit', 'block_hits', 'block_loads')
    if any(type(raw.get(k)) is not int or not 0 <= raw[k] <= 2**53 for k in counts):
        return {}
    if not (0 < raw['frames'] <= raw['padded_frames'] and 0 < raw['steps'] <= 1000
            and raw['actual_nfe'] > 0 and raw['block_hits'] + raw['block_loads'] == 50 * raw['actual_nfe']):
        return {}
    report = {k: raw[k] for k in counts}
    if type(raw.get('preloaded')) is int and 0 <= raw['preloaded'] <= 50:
        report['preloaded'] = raw['preloaded']
    if 'stream_slot' in raw:
        if type(raw['stream_slot']) is not bool:
            return {}
        if raw['stream_slot']:
            kept, loaded = raw['resident_limit'], report.get('preloaded')
            if (raw.get('accelerated') is not True or not 1 <= kept <= 48
                    or loaded not in (1, kept + 1)
                    or raw['block_hits'] != kept * (raw['actual_nfe'] - 1) + loaded):
                return {}
        report['stream_slot'] = raw['stream_slot']
    for key in ('attention', 'gemm', 'adapter_gemm', 'video_rope', 'ck_packing', 'step_cache', 'fast_preset', 'slot_policy'):
        val = raw.get(key)
        if isinstance(val, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,40}', val):
            report[key] = val
    if 'attention' not in report:
        return {}
    for key in ('vae_ck_int8', 'vae_dpp', 'vae_fused', 'reuse_v', 'accelerated', 'packed_weight_scales', 'vae_direct_half', 'gpu_event_capture', 'wmma_local_fence', 'compact_panels'):
        if type(raw.get(key)) is bool:
            report[key] = raw[key]
    if type(raw.get('free_at_plan_bytes')) is int and 0 < raw['free_at_plan_bytes'] <= 2**53:
        report['free_at_plan_mib'] = round(raw['free_at_plan_bytes'] / (1 << 20), 1)
    if type(raw.get('dense_warmup_steps')) is int and 0 <= raw['dense_warmup_steps'] <= report['steps']:
        report['dense_warmup_steps'] = raw['dense_warmup_steps']
    schedule = raw.get('step_attention')
    if (isinstance(schedule, list) and len(schedule) == report['steps'] <= 50
            and all(isinstance(v, str) and v in ('cached','ck-int8-tiled',report['attention']) for v in schedule)):
        report['step_attention'] = schedule
    if any(k in raw for k in ('step_hits','step_loads')):
        for key, total in [('step_hits','block_hits'), ('step_loads','block_loads')]:
            values = raw.get(key)
            if not (isinstance(values,list) and len(values) == report['steps']
                    and all(type(n) is int and 0 <= n <= 100 for n in values)
                    and sum(values) == report[total]):
                return {}
            if report['steps'] <= 50:
                report[key] = values
        if any(h + n not in (0, 50, 100) for h,n in zip(raw['step_hits'],raw['step_loads'])):
            return {}
    # Sampling excludes preload. Per-step values are a breakdown, never added to it.
    for key in ('input_vision', 'conditioning', 'preload', 'sampling_excluding_preload',
                'audio_decode', 'video_decode_and_mux', 'total'):
        ms = raw.get(key + '_ms')
        if type(ms) not in (int, float) or not 0 <= ms < 1e12:
            return {}
        report[key + '_s'] = round(ms / 1000, 3)
    times = raw.get('step_ms')
    if (isinstance(times, list) and len(times) == report['steps'] <= 50
            and all(type(t) in (int, float) and 0 <= t < 1e12 for t in times)):
        report['step_s'] = [round(t / 1000, 3) for t in times]
    for key in ('vae_tiles','vae_batches','vae_batch_capacity'):
        if type(raw.get(key)) is int and 0 < raw[key] <= 2**31:
            report[key] = raw[key]
    for key in ('vae_tiles','vae_setup'):
        ms = raw.get(key + '_ms')
        if type(ms) in (int,float) and 0 <= ms < 1e12:
            report[key + '_s'] = round(ms/1000,3)
    # Nested samples, not whole-render totals. Only the positive passes for
    # zero-based layers 0,24,49 are measured. No free-form text is persisted.
    samples = raw.get('sampled_gpu_layers')
    if isinstance(samples,list) and 0 < len(samples) <= min(50,report['steps']):
        keys = ('base_ms','lora_ms','attention_ms')
        if all(isinstance(row,dict) and row.get('layers') == [0,24,49]
               and type(row.get('step')) is int and 1 <= row['step'] <= report['steps']
               and all(isinstance(row.get(k),list) and len(row[k]) == 3
                       and all(type(t) in (int,float) and 0 <= t < 1e12 for t in row[k]) for k in keys)
               for row in samples):
            report['sampled_gpu_layers'] = [{k:row[k] for k in ('step','layers',*keys)} for row in samples]
            # A nested envelope cannot prove accurate attribution: the HIP
            # events themselves can stall the stream. Never publish phase means.
            previous = 0
            for row, stored in zip(samples, report['sampled_gpu_layers']):
                layer_ms = row.get('layer_ms')
                if not (report.get('step_s') and previous < row['step'] and isinstance(layer_ms, list)
                        and len(layer_ms) == 3 and all(type(v) in (float,int) and 0 < v < 1e12 for v in layer_ms)
                        and sum(layer_ms) <= times[row['step']-1] * 1.01 + 0.5
                        and all(sum(row[k][i] for k in keys) <= layer_ms[i] * 1.01 + 0.1 for i in range(3))):
                    report['gpu_intervals_nested'] = False
                    break
                stored['layer_ms'] = layer_ms
                previous = row['step']
            else:
                report['gpu_intervals_nested'] = True
    return report


class TaskManager:
    """Global task runner & live log/HUD broadcaster (single-GPU serial execution)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.task_type = ""
        self.title = ""
        self.progress_text = ""
        self.last_result: dict[str, Any] | None = None
        self.download_items: list[dict[str, str]] = []
        self.last_error: str = ""
        self.started_at: float = 0.0
        self.elapsed_sec: float = 0.0
        self.proc: subprocess.Popen[str] | None = None
        self.cancel_flag = False
        self.history: deque[str] = deque(maxlen=2000)
        self.hud_lines: list[str] = []
        self.hud_status: str = ""
        self.hud_meta: dict[str, Any] = {}
        self._last_hud_milestone: str = ""
        self._legacy_mode: bool = False
        self._legacy_notice_logged: bool = False
        self.subscribers: list[queue.Queue[dict[str, Any]]] = []

    def _record_hud_milestone(self, plain: str) -> None:
        cleaned = " ".join((plain or "").split())
        if not cleaned:
            return
        m = _HUD_MILESTONE_RE.search(cleaned)
        if not m:
            return
        key = m.group(1).lower()
        if key != self._last_hud_milestone:
            self._last_hud_milestone = key
            self.log(f"[Tela] {cleaned[:160]}")

    def _broadcast(self, payload: dict[str, Any]) -> None:
        for q in list(self.subscribers):
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except Exception:
                    pass

    def _ensure_legacy_notice(self) -> None:
        if self._legacy_notice_logged:
            return
        self._legacy_notice_logged = True
        self._legacy_mode = True
        self.log(_LEGACY_NOTICE)

    def _set_legacy_progress(self, plain: str, *, broadcast: bool = True) -> str:
        clean = _plain_hud_text(plain)
        if not clean:
            return ""
        summary = _legacy_progress_summary(clean)
        self.progress_text = summary
        qctrl = app_attr("QUEUE_CTRL")
        if qctrl is not None:
            qctrl.update_active_progress(self.progress_text)
        self.hud_status = summary
        self.hud_meta = {
            "kind": "legacy_text",
            "legacy_limited": True,
            "preview": False,
            "stage": "legacy",
            "summary": summary,
            "line": _clean_hud_text(clean)[:160],
            "speed_s_per_step": None,
            "eta_s": None,
            "elapsed_s": None,
        }
        if broadcast:
            self._broadcast({"hud_status": self.hud_status, "hud_meta": self.hud_meta})
        return summary

    def update_hud(self, lines: list[str]) -> None:
        lines_list = list(lines)
        self.hud_lines = lines_list
        qctrl = app_attr("QUEUE_CTRL")
        meta = _parse_tela_hud(lines_list)
        if meta:
            self._legacy_mode = False
            self.hud_meta = meta
            stage_line = str(meta.get("stage_line") or "")
            if stage_line and _HUD_MILESTONE_RE.search(stage_line):
                self._record_hud_milestone(stage_line)
            else:
                for raw_ln in lines_list:
                    plain = _plain_hud_text(raw_ln)
                    if plain and _HUD_MILESTONE_RE.search(plain):
                        self._record_hud_milestone(_clean_hud_text(plain))
                        break
            if meta.get("summary"):
                self.progress_text = str(meta["summary"])[:140]
                if qctrl is not None:
                    qctrl.update_active_progress(self.progress_text)
            self._broadcast({"hud_lines": self.hud_lines, "hud_meta": self.hud_meta})
            return
        legacy_line = ""
        for raw_ln in reversed(lines_list):
            plain = _plain_hud_text(raw_ln)
            if plain and _LEGACY_TEXT_RE.search(plain):
                legacy_line = plain
                break
        if legacy_line:
            # Old engines only print plain text progress (often wrapped in cursor
            # hide/show by older wrappers).  Preserve it as log lines and never
            # fabricate speed/ETA/preview or completion from it.
            self._ensure_legacy_notice()
            for raw_ln in lines_list:
                plain = _plain_hud_text(raw_ln)
                if plain and _HUD_MILESTONE_RE.search(plain):
                    self._record_hud_milestone(_clean_hud_text(plain))
            self.hud_lines = []
            self._set_legacy_progress(legacy_line, broadcast=False)
            self._broadcast({"hud_lines": [], "hud_status": self.hud_status, "hud_meta": self.hud_meta})
            return
        self.hud_meta = {}
        for raw_ln in lines_list:
            plain = _plain_hud_text(raw_ln)
            if plain and _HUD_MILESTONE_RE.search(plain):
                self.progress_text = plain[:140]
                if qctrl is not None:
                    qctrl.update_active_progress(self.progress_text)
                self._record_hud_milestone(plain)
                break
        self._broadcast({"hud_lines": self.hud_lines, "hud_meta": self.hud_meta})

    def update_hud_status(self, raw_line: str) -> None:
        if not raw_line and self._legacy_mode:
            # Keep the legacy limitation/status visible after a wrapper's cursor
            # restore; clear_hud at the next task start resets it.
            return
        self.hud_status = raw_line
        plain = _plain_hud_text(raw_line)
        if plain:
            meta = _parse_status_hud(plain)
            if meta:
                self.hud_meta = meta
                self._record_hud_milestone(_clean_hud_text(plain))
                self.progress_text = str(meta.get("summary") or plain)[:140]
                qctrl = app_attr("QUEUE_CTRL")
                if qctrl is not None:
                    qctrl.update_active_progress(self.progress_text)
                self._broadcast({"hud_status": self.hud_status, "hud_meta": self.hud_meta})
                return
            self._record_hud_milestone(plain)
            self.progress_text = plain[:140]
            qctrl = app_attr("QUEUE_CTRL")
            if qctrl is not None:
                qctrl.update_active_progress(self.progress_text)
        self._broadcast({"hud_status": self.hud_status})

    def _append_log_line(self, line: str, preserve_ansi: bool = False, raw_msg: str = "") -> None:
        with self.lock:
            self.history.append(line)
        debug_log_file = app_attr("DEBUG_LOG_FILE", DEBUG_LOG_FILE)
        try:
            with open(debug_log_file, "a", encoding="utf-8") as lf:
                lf.write(line + "\n")
        except OSError:
            pass
        payload: dict[str, Any] = {"line": line}
        if preserve_ansi and "\x1b[" in raw_msg:
            prefix = line[: len(line) - len(ANSI_RE.sub("", raw_msg).rstrip("\r\n"))]
            payload["ansi"] = f"{prefix}{raw_msg.rstrip(chr(13) + chr(10))}"
        self._broadcast(payload)

    def log(self, msg: str, is_progress_cr: bool = False, preserve_ansi: bool = False) -> None:
        clean = ANSI_RE.sub("", msg).rstrip("\r\n")
        if not clean.strip():
            return
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        prefix = f"[{ts}] [进度] " if is_progress_cr else f"[{ts}] "
        line = f"{prefix}{clean}"
        self.progress_text = clean[:140]
        qctrl = app_attr("QUEUE_CTRL")
        if qctrl is not None:
            qctrl.update_active_progress(self.progress_text)
        self._append_log_line(line, preserve_ansi=preserve_ansi, raw_msg=msg)
        low = clean.lower()
        if "context windowing enabled" in low:
            self._append_log_line(
                f"{prefix}⚠ 提示：tela 引擎因显存预算上限自动切分了时间窗，建议提高显存预设、减少参考图或降低分辨率，或用 || 分段写作避免重复。"
            )
        elif "using the full prompt for all" in low or "last beat will repeat" in low:
            self._append_log_line(
                f"{prefix}⚠ 提示：当前时间窗数多于 || 提示词段数，多出窗口将复用原提示词；长视频建议用 || 拆分各段剧情。"
            )
        if not clean.startswith("[Tela] ") and _LEGACY_TEXT_RE.search(clean):
            self._ensure_legacy_notice()
            self._set_legacy_progress(clean)

    def _begin_task_runtime(self, task_type: str, title: str, *, preserve_debug_log: bool = False) -> None:
        with self.lock:
            self.running = True
            self.task_type = task_type
            self.title = title
            self.progress_text = "正在启动..."
            self.last_error = ""
            self.last_result = None
            self.download_items = []
            self.started_at = time.monotonic()
            self.elapsed_sec = 0.0
            self.cancel_flag = False
            self.history.clear()
            self.hud_lines = []
            self.hud_status = ""
            self.hud_meta = {}
            self._last_hud_milestone = ""
            self._legacy_mode = False
            self._legacy_notice_logged = False
            self._broadcast({"clear_hud": True, "hud_meta": {}})
            studio_ver = app_attr("STUDIO_VERSION", STUDIO_VERSION)
            debug_log_file = app_attr("DEBUG_LOG_FILE", DEBUG_LOG_FILE)
            try:
                header = f"=== Tela Studio v{studio_ver} Debug Log ({datetime.datetime.now().isoformat()}) ===\n"
                if preserve_debug_log and debug_log_file.is_file():
                    with open(debug_log_file, "a", encoding="utf-8") as lf:
                        lf.write(f"\n=== Queue Task: {title} ({datetime.datetime.now().isoformat()}) ===\n")
                else:
                    debug_log_file.write_text(header, encoding="utf-8")
            except OSError:
                pass

    def run_queued_render(self, item: dict[str, Any]) -> dict[str, Any]:
        """Execute one queued creative render task synchronously inside BatchQueueController's pump thread."""
        title = str(item.get("title") or "渲染任务")
        kind = str(item.get("kind") or "generate")
        target_fn = item.get("_fn")
        target_args = item.get("_args") or ()
        if kind != "image":
            image_session = app_attr("IMAGE_SESSION", None)
            if image_session is not None:
                image_session.release()
        self._begin_task_runtime("generate", title, preserve_debug_log=bool(item.get("_pump_continuing")))
        self._broadcast({"queue_event": "start", "task_id": item.get("id", ""), "title": title})
        self.log(f"▶ 开始任务：{title} (类型={kind})")
        self.log(f"[调试信息] Python={sys.executable} | 工作目录={app_attr('ROOT_DIR', ROOT_DIR)}")
        status = "done"
        try:
            res = target_fn(*target_args)
            if self.cancel_flag:
                status = "canceled"
                self.last_error = "任务已手动取消"
                self.log("⏹ 任务已由用户手动取消。")
            else:
                self.last_result = res or {"ok": True}
                if self.started_at:
                    self.elapsed_sec = round(time.monotonic() - self.started_at, 1)
                elapsed_text = fmt_elapsed(self.elapsed_sec)
                self.log(f"✅ 任务完成：{title}（总耗时 {elapsed_text}）")
        except RuntimeError as exc:
            status = "canceled" if self.cancel_flag else "failed"
            self.last_error = "任务已手动取消" if self.cancel_flag else str(exc)
            self.log(f"❌ 任务未完成：{self.last_error}")
        except Exception as exc:
            status = "canceled" if self.cancel_flag else "failed"
            self.last_error = "任务已手动取消" if self.cancel_flag else str(exc)
            self.log(f"❌ 程序内部异常：{self.last_error}")
            for tb_line in traceback.format_exc().splitlines():
                if tb_line.strip():
                    self.log(f"  [Traceback] {tb_line}")
        finally:
            with self.lock:
                self.proc = None
                self.running = False
                if self.started_at:
                    self.elapsed_sec = round(time.monotonic() - self.started_at, 1)
                elapsed_text = fmt_elapsed(self.elapsed_sec)
                if self.last_error:
                    self.progress_text = f"总耗时 {elapsed_text} · 已中止"
                    # Never leave a cancelled/failed task showing a stale HUD
                    # frame (which could say `done`) as if it had succeeded.
                    self.hud_lines = []
                    self.hud_status = ""
                    self.hud_meta = {}
                    self._legacy_mode = False
                    self._broadcast({"clear_hud": True, "hud_meta": {}})
                else:
                    self.progress_text = f"总耗时 {elapsed_text}"
        return {
            "status": status,
            "result": self.last_result,
            "error": self.last_error,
            "elapsed_sec": self.elapsed_sec,
            "elapsed_text": fmt_elapsed(self.elapsed_sec),
            "progress_text": self.progress_text,
        }

    def start_task(self, task_type: str, title: str, target_fn, *args) -> None:
        """Exclusive entry point for system maintenance tasks (env_fix / download / quantize / update)."""
        qctrl = app_attr("QUEUE_CTRL")
        if qctrl is not None:
            try:
                qctrl.acquire_system_task(title)
            except RuntimeError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        with self.lock:
            if self.running:
                if qctrl is not None:
                    qctrl.release_system_task()
                raise HTTPException(status_code=409, detail=f"当前正在执行任务：{self.title}，请等待完成或先点击停止。")
        image_session = app_attr("IMAGE_SESSION", None)
        if image_session is not None:
            image_session.release(after_task=True)
        self._begin_task_runtime(task_type, title)

        def wrapper() -> None:
            self.log(f"▶ 开始任务：{title} (类型={task_type})")
            self.log(f"[调试信息] Python={sys.executable} | 工作目录={app_attr('ROOT_DIR', ROOT_DIR)}")
            try:
                res = target_fn(*args)
                if self.cancel_flag:
                    self.last_error = "任务已手动取消"
                    self.log("⏹ 任务已由用户手动取消。")
                else:
                    self.last_result = res or {"ok": True}
                    if self.started_at:
                        self.elapsed_sec = round(time.monotonic() - self.started_at, 1)
                    elapsed_text = fmt_elapsed(self.elapsed_sec)
                    self.log(f"✅ 任务完成：{title}（总耗时 {elapsed_text}）")
            except RuntimeError as exc:
                if self.cancel_flag:
                    self.last_error = "任务已手动取消"
                    self.log("⏹ 任务已由用户手动取消。")
                else:
                    self.last_error = str(exc)
                    self.log(f"❌ 任务未完成：{exc}")
            except Exception as exc:
                if self.cancel_flag:
                    self.last_error = "任务已手动取消"
                    self.log("⏹ 任务已由用户手动取消。")
                else:
                    self.last_error = str(exc)
                    self.log(f"❌ 程序内部异常：{exc}")
                    for tb_line in traceback.format_exc().splitlines():
                        if tb_line.strip():
                            self.log(f"  [Traceback] {tb_line}")
            finally:
                with self.lock:
                    self.proc = None
                    for item in self.download_items:
                        if item["state"] in ("downloading", "verifying"):
                            item["state"] = "cancelled" if self.cancel_flag else "failed"
                    self.running = False
                    if self.started_at:
                        self.elapsed_sec = round(time.monotonic() - self.started_at, 1)
                    if self.last_error:
                        self.progress_text = f"总耗时 {fmt_elapsed(self.elapsed_sec)} · 已中止"
                    else:
                        self.progress_text = f"总耗时 {fmt_elapsed(self.elapsed_sec)}"
                if qctrl is not None:
                    qctrl.release_system_task()

        threading.Thread(target=wrapper, daemon=True).start()

    def set_download_item(self, model_id: str, **fields: str) -> None:
        with self.lock:
            for item in self.download_items:
                if item["id"] == model_id:
                    item.update(fields)
                    break

    def download_snapshot(self) -> list[dict[str, str]]:
        with self.lock:
            return [dict(item) for item in self.download_items]

    def run_cmd(
        self,
        cmd: list[str],
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        capture_tela_hud: bool = False,
        video_profile: dict[str, Any] | None = None,
    ) -> int:
        if self.cancel_flag:
            raise RuntimeError("任务已取消")
        os_mod = app_attr("os", os)
        subproc_mod = app_attr("subprocess", subprocess)
        work_cwd = cwd or app_attr("BIN_DIR", BIN_DIR)
        cmd_display = " ".join(f'"{c}"' if (" " in c and not c.startswith('"')) else c for c in cmd)
        self.log(f"[CMD] {cmd_display}")
        if env:
            env_summary = ", ".join(f"{k}={v}" for k, v in env.items() if v != "")
            if env_summary:
                self.log(f"[ENV] {env_summary}")

        app_attr("inject_nvidia_cuda_paths", inject_nvidia_cuda_paths)()
        merged_env = dict(os_mod.environ)
        merged_env["PYTHONUNBUFFERED"] = "1"
        merged_env["PYTHONUTF8"] = "1"
        merged_env["PYTHONIOENCODING"] = "utf-8"
        merged_env["NO_COLOR"] = "1"
        merged_env["PIP_PROGRESS_BAR"] = "on"
        merged_env["TQDM_MININTERVAL"] = "1.0"
        if env:
            for k, v in env.items():
                if v == "":
                    merged_env.pop(k, None)
                else:
                    merged_env[k] = v

        stage_fn = app_attr("_stage_tela_cmd_for_windows")
        if stage_fn is None:
            try:
                from studio.services.generation_runner import _stage_tela_cmd_for_windows as stage_fn
            except ImportError:
                stage_fn = None
        if stage_fn is not None:
            exec_cmd, staged_files = stage_fn(cmd)
        else:
            exec_cmd, staged_files = list(cmd), []
        creationflags = subproc_mod.CREATE_NO_WINDOW if os_mod.name == "nt" else 0
        stream = None
        try:
            if capture_tela_hud:
                proc = subproc_mod.Popen(
                    exec_cmd,
                    cwd=str(work_cwd),
                    env=merged_env,
                    stdout=subproc_mod.PIPE,
                    stderr=subproc_mod.STDOUT,
                    bufsize=0,
                    creationflags=creationflags,
                )
                assert proc.stdout is not None
                stream = io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace", newline="")
            else:
                proc = subproc_mod.Popen(
                    exec_cmd,
                    cwd=str(work_cwd),
                    env=merged_env,
                    stdout=subproc_mod.PIPE,
                    stderr=subproc_mod.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=creationflags,
                )
                assert proc.stdout is not None
                stream = proc.stdout
            with self.lock:
                if self.cancel_flag:
                    if proc.poll() is None:
                        proc.terminate()
                    raise RuntimeError("任务已取消")
                self.proc = proc

            buf = ""
            last_cr_emit = 0.0

            def log_line(msg: str, **kwargs: Any) -> None:
                if video_profile is not None and msg.startswith('TELA_VIDEO_PROFILE_V1 '):
                    prof_fn = app_attr("_rocm_video_profile", _rocm_video_profile)
                    video_profile.update(prof_fn(msg))
                self.log(msg, **kwargs)

            hud_parser = (
                TelaHudParser(
                    on_hud=self.update_hud,
                    on_status=self.update_hud_status,
                    on_log=log_line,
                )
                if capture_tela_hud
                else None
            )
            while True:
                ch = stream.read(1)
                if not ch:
                    if hud_parser is not None:
                        hud_parser.flush()
                    elif buf.strip():
                        self.log(buf, preserve_ansi=False)
                    break

                if hud_parser is not None:
                    hud_parser.feed_char(ch)
                else:
                    if ch == "\n":
                        if buf.strip():
                            self.log(buf, is_progress_cr=False)
                        buf = ""
                    elif ch == "\r":
                        now = time.monotonic()
                        if buf.strip() and (now - last_cr_emit >= 0.9 or "100%" in buf):
                            self.log(buf, is_progress_cr=True)
                            last_cr_emit = now
                        buf = ""
                    else:
                        buf += ch

                if self.cancel_flag and proc.poll() is None:
                    proc.terminate()
                    break

            if capture_tela_hud and self.hud_lines:
                summary_parts = [ANSI_RE.sub("", ln).replace("▀", "").strip() for ln in self.hud_lines]
                summary_parts = [s for s in summary_parts if s]
                if summary_parts:
                    debug_log_file = app_attr("DEBUG_LOG_FILE", DEBUG_LOG_FILE)
                    try:
                        with open(debug_log_file, "a", encoding="utf-8") as lf:
                            lf.write("[TELA HUD SUMMARY]\n" + "\n".join(summary_parts) + "\n")
                    except OSError:
                        pass

            rc = proc.wait()
            self.log(f"[EXIT] 子进程退出码: {rc}")
            return rc
        finally:
            with self.lock:
                self.proc = None
            if stream is not None:
                stream.close()
            for sf in staged_files:
                try:
                    sf.unlink(missing_ok=True)
                except OSError:
                    pass

    def last_tela_error(self) -> str:
        """Finds the actual `tela:` error line, ignoring `[tela:perf]` timing lines."""
        with self.lock:
            lines_snap = list(self.history)
        best_tela_ver = app_attr("BEST_TELA_VERSION", BEST_TELA_VERSION)
        for line in reversed(lines_snap):
            if "[tela:perf]" in line:
                continue
            m = re.search(r"(?:^|\s)tela:\s*(.+)$", line)
            if m:
                err = m.group(1).strip()
                low = err.lower()
                if (
                    "no mapping for the unicode character" in low
                    or "invalid utf-8 byte" in low
                    or "prompt file is not valid utf-8" in low
                    or "prompt file is utf-16" in low
                ):
                    try:
                        from studio.core.hardware_doctor import _engine_backend as _default_backend
                    except Exception:
                        _default_backend = lambda: "cuda"
                    backend_fn = app_attr("_engine_backend", _default_backend)
                    hint = (
                        "请确保导入文本/路径使用 UTF-8 编码"
                        if backend_fn() == "rocm"
                        else f"请升级 bin/tela.exe 至 v{best_tela_ver}+，并确保导入文本/路径使用 UTF-8 编码"
                    )
                    return f"{err}（检测到 Windows 中文 GBK/UTF-8 编码兼容错误：{hint}）"
                return err
        return ""

    def cancel(self) -> None:
        with self.lock:
            self.cancel_flag = True
            if self.proc and self.proc.poll() is None:
                try:
                    self.proc.terminate()
                except Exception:
                    pass


__all__ = [
    "TaskManager",
    "TelaHudParser",
    "_HUD_MILESTONE_RE",
    "_rocm_video_profile",
    "fmt_elapsed",
]
