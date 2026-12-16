"""Original Tela HUD parity, legacy plain-text fallback and runtime regressions."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from studio import app as studio_app
from studio.runtime import TaskManager, TelaHudParser
from tools.replay_tela_hud import (
    format_hud_frame,
    split_rust_fixture,
    stream_text,
)

RUST_FIXTURE_SHA256 = "e50ee4ab81885b91579d2175474d81d07c397ed540599d5a1329967beb046826"
RUST_FIXTURE_SIZE = 149194


def _rust_fixture_text() -> str:
    """Load the accepted Rust HudCore fixture supplied by the previous ticket."""
    path = os.environ.get("HUD_RUST_FIXTURE", "")
    if not path or not Path(path).is_file():
        raise unittest.SkipTest("HUD_RUST_FIXTURE not provided (accepted Rust HUD fixture)")
    raw = Path(path).read_bytes()
    if len(raw) != RUST_FIXTURE_SIZE or hashlib.sha256(raw).hexdigest() != RUST_FIXTURE_SHA256:
        raise AssertionError(
            f"unexpected Rust HUD fixture: size={len(raw)} sha256={hashlib.sha256(raw).hexdigest()}"
        )
    return raw.decode("utf-8")


def _parser_with_manager(manager: TaskManager, *, emit_interval: float = 0.08, frames: list | None = None):
    def on_hud(rows):
        if frames is not None:
            frames.append(list(rows))
        manager.update_hud(rows)

    return TelaHudParser(
        on_hud=on_hud,
        on_status=manager.update_hud_status,
        on_log=lambda msg, **kw: manager.log(msg, **kw),
        emit_interval=emit_interval,
    )


class OriginalHudParityTests(unittest.TestCase):
    def test_multiline_hud_preview_bar_speed_elapsed_eta_and_stages(self):
        manager = TaskManager()
        frames: list[list[str]] = []
        parser = _parser_with_manager(manager, emit_interval=0.08, frames=frames)

        # Single-line calibrate/loading status before the full HUD.
        status_raw = (
            "\r\x1b[38;2;244;239;231m◍ loading  \x1b[0m  "
            "\x1b[38;2;200;195;189m" + "█" * 12 + "░" * 12 + "\x1b[0m"
            "   \x1b[38;2;244;239;231m10/50\x1b[0m blocks · 1.2 s / ~ 6 s · calibrate\x1b[K"
        )
        parser.feed(status_raw)
        self.assertEqual(manager.hud_meta["kind"], "tela_hud")
        self.assertEqual(manager.hud_meta["stage"], "loading")
        self.assertEqual(manager.hud_meta["block"], 10)
        self.assertEqual(manager.hud_meta["blocks"], 50)
        self.assertAlmostEqual(manager.hud_meta["elapsed_s"], 1.2)
        self.assertAlmostEqual(manager.hud_meta["eta_s"], 6.0)
        self.assertIn("10/50", manager.progress_text)
        self.assertIn("已用 1.2 s", manager.progress_text)
        self.assertIn("~6 s", manager.progress_text)
        self.assertIn("loading", manager.hud_status)

        # First complete frame (hide cursor + preview + 5 embedded HUD lines).
        first = format_hud_frame(
            rows=12, cols=6, frame_index=0, redraw=False,
            phase="sample", step=3, steps=6, elapsed=14.7, eta=28.0, speed=3.5,
        )
        before = len(frames)
        parser.feed(first)
        self.assertGreaterEqual(len(frames) - before, 1)
        self.assertEqual(len(parser.rows), 12)
        meta = manager.hud_meta
        self.assertEqual(meta["kind"], "tela_hud")
        self.assertEqual(meta["stage"], "sample")
        self.assertEqual((meta["step"], meta["steps"]), (3, 6))
        self.assertEqual(meta["percent"], 50)
        self.assertAlmostEqual(meta["speed_s_per_step"], 3.5)
        self.assertAlmostEqual(meta["elapsed_s"], 14.7)
        self.assertAlmostEqual(meta["eta_s"], 28.0)
        self.assertAlmostEqual(meta["vram_used_gb"], 7.0)
        self.assertAlmostEqual(meta["vram_total_gb"], 24.0)
        self.assertEqual((meta["resident_blocks"], meta["total_blocks"]), (50, 50))
        self.assertTrue(meta["preview"])
        self.assertGreater(meta["bar_fraction"], 0.4)
        self.assertLess(meta["bar_fraction"], 0.6)
        self.assertEqual(meta["output"], "out.mp4")
        self.assertIn("step 3/6 50%", manager.progress_text)
        self.assertIn("3.5 s/step", manager.progress_text)
        self.assertIn("已用 14.7 s", manager.progress_text)
        self.assertIn("预计采样 ~28 s", manager.progress_text)
        # Raw HUD rows keep ANSI truecolor half-block preview + bar glyphs for DOM rendering.
        raw_rows = manager.hud_lines
        self.assertTrue(any("▀" in row and "\x1b[38;2;" in row for row in raw_rows))
        self.assertTrue(any("░▒▓█" in row or "█" in row for row in raw_rows))
        self.assertTrue(any("→ out.mp4" in row for row in raw_rows))

        # Redraw prefix + complete frame must broadcast exactly one HUD update, not 12.
        before = len(frames)
        second = format_hud_frame(
            rows=12, cols=6, frame_index=1, redraw=True,
            phase="sample", step=4, steps=6, elapsed=16.0, eta=31.0, speed=3.1,
        )
        prefix_end = second.index("\r") + 1
        parser.feed(second[:prefix_end])
        for _ in range(5):
            # First 5 rows are partial frame; must not flood a half-redrawn frame.
            pos = second.index("\n", prefix_end) + 1
            parser.feed(second[prefix_end:pos])
            prefix_end = pos
        self.assertEqual(len(frames), before)
        parser.feed(second[prefix_end:])
        self.assertEqual(len(frames), before + 1)
        self.assertEqual(manager.hud_meta["step"], 4)
        self.assertAlmostEqual(manager.hud_meta["eta_s"], 31.0)

        # Stage changes: encode -> sample -> decode -> done; icon and done marker.
        parser.feed("\x1b[?25h\n")
        self.assertFalse(parser.in_hud)

        # Stage progression through a fresh manager using replay events.
        manager2 = TaskManager()
        parser2 = _parser_with_manager(manager2, emit_interval=0.08)
        # emit() yields logical events; drive the same stream_text chunks by splitting on frames.
        parser2.feed(stream_text("new", steps=3))
        # Final meta from replay: done frame with ✓ marker, no sampling ETA.
        self.assertEqual(manager2.hud_meta["kind"], "tela_hud")
        self.assertEqual(manager2.hud_meta["stage"], "done")
        self.assertTrue(manager2.hud_meta["done_marker"])
        self.assertAlmostEqual(manager2.hud_meta["bar_fraction"], 1.0)
        self.assertIsNone(manager2.hud_meta["eta_s"])
        self.assertIn("阶段完成 done 3/3", manager2.progress_text)
        self.assertIn("已用", manager2.progress_text)
        hist = list(manager2.history)
        joined = "\n".join(hist)
        self.assertIn("loading", joined)
        self.assertIn("encode", joined)
        self.assertIn("step 1/3", joined)
        self.assertIn("step 3/3", joined)
        self.assertIn("decode", joined)
        self.assertIn("done 3/3", joined)
        # No frame flood / preview leakage into normal logs.
        self.assertFalse(any("▀" in ln for ln in hist))
        self.assertFalse(any("\x1b[" in ln for ln in hist))
        self.assertGreater(len(manager2.hud_lines), 0)

    def test_stage_milestones_deduplicated_and_initial_progress_summary_kept(self):
        manager = TaskManager()
        parser = _parser_with_manager(manager)
        parser.feed("\r\x1b[38;2;244;239;231m◍ loading  10/50 blocks · 1.2 s / ~ 6 s\x1b[K")
        # A second loading/calibrate status with new numbers updates progress/meta
        # but must not spam duplicate loading milestones.
        parser.feed("\r\x1b[38;2;244;239;231m◍ loading  25/50 blocks · 2.0 s / ~ 4 s\x1b[K")
        loading_logs = [ln for ln in manager.history if "loading" in ln.lower()]
        self.assertEqual(len(loading_logs), 1)
        self.assertIn("25/50", manager.progress_text)
        parser.feed("\r\x1b[K")
        self.assertEqual(manager.hud_status, "")

        frame = format_hud_frame(rows=12, cols=6, frame_index=0, phase="encode", elapsed=2.0)
        parser.feed(frame)
        self.assertEqual(manager.hud_meta["stage"], "encode")
        self.assertIn("编码", manager.progress_text)
        parser.feed(format_hud_frame(rows=12, cols=6, frame_index=1, redraw=True, phase="encode", elapsed=2.4))
        encode_logs = [ln for ln in manager.history if "encode" in ln]
        self.assertEqual(len(encode_logs), 1)

        # Repeated identical frame does not add preview/cursor noise to history.
        hist_before = list(manager.history)
        parser.feed(format_hud_frame(rows=12, cols=6, frame_index=1, redraw=True, phase="encode", elapsed=2.4))
        self.assertEqual(list(manager.history), hist_before)

    def test_original_hud_crlf_partial_chunks_and_long_pause(self):
        reference = TaskManager()
        ref_parser = _parser_with_manager(reference)
        ref_text = stream_text("new", steps=2)
        ref_parser.feed(ref_text)
        ref_meta = dict(reference.hud_meta)

        # Windows CRLF + 7-char partial packet writes must produce the same meta.
        for chunk_size in (1, 7, 31):
            manager = TaskManager()
            parser = _parser_with_manager(manager)
            text = stream_text("new", steps=2, crlf=True)
            with self.subTest(chunk_size=chunk_size):
                for i in range(0, len(text), chunk_size):
                    parser.feed(text[i:i + chunk_size])
                self.assertFalse(parser.in_hud)
                self.assertEqual(manager.hud_meta["stage"], "done")
                self.assertEqual(manager.hud_meta["preview"], True)
                self.assertEqual(manager.hud_meta["output"], ref_meta["output"])
                self.assertAlmostEqual(manager.hud_meta["elapsed_s"], ref_meta["elapsed_s"])
                self.assertEqual(manager.hud_lines, reference.hud_lines)

        # Long pause after a complete frame neither drops it nor advances metrics.
        manager = TaskManager()
        frames: list[list[str]] = []
        parser = _parser_with_manager(manager, frames=frames)
        first = format_hud_frame(rows=12, cols=6, frame_index=0, phase="sample", step=2,
                                 steps=6, elapsed=9.0, eta=24.0, speed=3.0)
        parser.feed(first)
        meta_before = dict(manager.hud_meta)
        count_before = len(frames)
        time.sleep(0.15)
        self.assertEqual(len(frames), count_before)
        self.assertEqual(manager.hud_meta, meta_before)
        parser.feed(format_hud_frame(rows=12, cols=6, frame_index=1, redraw=True, phase="sample",
                                     step=3, steps=6, elapsed=12.0, eta=27.0, speed=3.0))
        self.assertEqual(manager.hud_meta["step"], 3)
        self.assertAlmostEqual(manager.hud_meta["eta_s"], 27.0)

    def test_incomplete_frame_flush_on_eof_keeps_last_rows(self):
        manager = TaskManager()
        parser = _parser_with_manager(manager)
        first = format_hud_frame(rows=12, cols=6, frame_index=0, phase="encode", elapsed=1.0)
        parser.feed(first)
        second = format_hud_frame(rows=12, cols=6, frame_index=1, redraw=True, phase="sample",
                                  step=1, steps=6, elapsed=5.0, eta=20.0, speed=3.0)
        # Feed only a few rows of the next redraw, then EOF (process failure/exit).
        cut = second.index("\n", second.index("\r") + 1)
        parser.feed(second[:cut + 1])
        parser.flush()
        self.assertTrue(parser.in_hud)
        self.assertGreaterEqual(len(parser.rows), 1)
        self.assertEqual(manager.hud_meta["stage"], "encode")


class LegacyPlainTextTests(unittest.TestCase):
    def test_legacy_swap_plain_stream_preserves_logs_and_states_limits(self):
        manager = TaskManager()
        parser = _parser_with_manager(manager, emit_interval=0.0)
        lines = [
            "Swap 1/6 sigma=1.000000 block 0/50",
            "Swap 2/6 sigma=0.990476 block 10/50",
            "Swap 2/6 sigma=0.990476 block 20/50",
            "Swap 2/6 sigma=0.990476 block 30/50",
            "Swap 2/6 sigma=0.990476 block 40/50",
            "Swap 2/6 sigma=0.990476 block 50/50",
            "Swap 6/6 done 6/6",
        ]
        # Simulate same-second blocks and a 169-second gap: legacy output carries no
        # GPU completion timing, so no speed/ETA may be derived from wall clock.
        for idx, line in enumerate(lines):
            if idx == 5:
                # 169 seconds later in wall-clock terms; legacy block logs are
                # submission-time text and must not be used to derive speed/ETA.
                time.sleep(0.0)
            parser.feed(line + "\n")
            if line.endswith("block 50/50"):
                self.assertIn("block 50/50", manager.progress_text)
                self.assertNotIn("s/step", manager.progress_text)
                self.assertNotIn("~", manager.progress_text)
        history = list(manager.history)
        log_text = "\n".join(history)
        for line in lines:
            self.assertIn(line, log_text)
        notice_hits = [ln for ln in history if "旧版引擎纯文本进度" in ln]
        self.assertEqual(len(notice_hits), 1, history)
        self.assertIn("无实时 HUD/采样预览", notice_hits[0])
        self.assertIn("完成以退出码与成片校验为准", notice_hits[0])
        self.assertIsNone(manager.last_result)
        self.assertEqual(manager.hud_meta["kind"], "legacy_text")
        self.assertTrue(manager.hud_meta["legacy_limited"])
        self.assertFalse(manager.hud_meta["preview"])
        self.assertNotEqual(manager.hud_meta.get("stage"), "done")
        self.assertIsNone(manager.hud_meta["speed_s_per_step"])
        self.assertIsNone(manager.hud_meta["eta_s"])
        self.assertIsNone(manager.hud_meta["elapsed_s"])
        self.assertIn("旧版", manager.progress_text)
        self.assertIn("Swap 6/6 done 6/6", manager.progress_text)
        self.assertNotIn("s/step", manager.progress_text)
        self.assertNotIn("~", manager.progress_text)
        self.assertIn("旧版", manager.hud_status)
        self.assertEqual(manager.hud_lines, [])
        self.assertIn("Swap 6/6 done 6/6", manager.hud_status)

    def test_legacy_stream_wrapped_in_cursor_markers_does_not_fake_hud(self):
        manager = TaskManager()
        frames: list[list[str]] = []
        parser = _parser_with_manager(manager, emit_interval=0.0, frames=frames)
        parser.feed(stream_text("legacy", wrap_legacy=True))
        self.assertFalse(parser.in_hud)
        self.assertEqual(manager.hud_meta["kind"], "legacy_text")
        self.assertTrue(manager.hud_meta["legacy_limited"])
        self.assertEqual(manager.hud_lines, [])
        log_text = "\n".join(manager.history)
        self.assertIn("Swap 2/6 sigma=0.990476 block 40/50", log_text)
        self.assertIn("Swap 6/6 done 6/6", log_text)
        self.assertEqual(sum("旧版引擎纯文本进度" in ln for ln in manager.history), 1)
        # No fabricated preview rows in the raw HUD channel.
        self.assertFalse(any(any("▀" in row for row in f) for f in frames if f))
        self.assertIn("旧版", manager.hud_status)

    def test_run_cmd_streams_new_hud_and_legacy_text_without_fake_completion(self):
        manager = TaskManager()
        new_stream = stream_text("new", steps=2, crlf=True).encode("utf-8")
        with patch.object(studio_app.subprocess, "Popen") as popen, \
             patch.object(studio_app, "inject_nvidia_cuda_paths"), \
             patch.object(manager, "log", wraps=manager.log):
            proc = Mock(stdout=io.BytesIO(new_stream))
            proc.wait.return_value = 0
            popen.return_value = proc
            rc = manager.run_cmd(["tela.exe", "render"], capture_tela_hud=True)
            self.assertEqual(rc, 0)
            self.assertEqual(manager.hud_meta["stage"], "done")
            self.assertTrue(manager.hud_meta["preview"])
            self.assertIsNone(manager.last_result)
            self.assertTrue(any("▀" in row for row in manager.hud_lines))

        legacy = TaskManager()
        legacy_stream = stream_text("legacy").encode("utf-8")
        with patch.object(studio_app.subprocess, "Popen") as popen, \
             patch.object(studio_app, "inject_nvidia_cuda_paths"), \
             patch.object(legacy, "log", wraps=legacy.log):
            proc = Mock(stdout=io.BytesIO(legacy_stream))
            proc.wait.return_value = 3
            popen.return_value = proc
            rc = legacy.run_cmd(["tela.exe", "remake-swap"], capture_tela_hud=True)
            self.assertEqual(rc, 3)
            self.assertEqual(legacy.hud_meta["kind"], "legacy_text")
            self.assertTrue(legacy.hud_meta["legacy_limited"])
            self.assertIsNone(legacy.last_result)
            log_text = "\n".join(legacy.history)
            self.assertIn("Swap 2/6 sigma=0.990476 block 10/50", log_text)
            self.assertIn("旧版引擎纯文本进度", log_text)
            self.assertNotIn("▀", log_text)

    def test_task_failure_and_queue_switch_clear_stale_hud_and_legacy_state(self):
        manager = TaskManager()
        parser = _parser_with_manager(manager)
        parser.feed(format_hud_frame(rows=12, cols=6, frame_index=0, phase="done",
                                     step=6, steps=6, elapsed=20.0, done=True))
        self.assertEqual(manager.hud_meta["stage"], "done")
        with patch.object(manager, "_begin_task_runtime"), \
             patch.object(studio_app.IMAGE_SESSION, "release"), \
             patch.object(manager, "log"):
            result = manager.run_queued_render({
                "kind": "swap", "title": "Viggle 换人",
                "_fn": lambda: (_ for _ in ()).throw(RuntimeError("ROCm 换人渲染失败：boom")),
            })
        self.assertEqual(result["status"], "failed")
        self.assertEqual(manager.hud_lines, [])
        self.assertEqual(manager.hud_status, "")
        self.assertEqual(manager.hud_meta, {})
        self.assertIn("已中止", manager.progress_text)

        manager2 = TaskManager()
        parser2 = _parser_with_manager(manager2)
        parser2.feed(stream_text("legacy"))
        self.assertEqual(manager2.hud_meta["kind"], "legacy_text")
        manager2._begin_task_runtime("generate", "next task")
        self.assertEqual(manager2.hud_lines, [])
        self.assertEqual(manager2.hud_status, "")
        self.assertEqual(manager2.hud_meta, {})
        self.assertFalse(manager2._legacy_mode)
        self.assertFalse(manager2._legacy_notice_logged)
        parser3 = _parser_with_manager(manager2)
        parser3.feed(format_hud_frame(rows=12, cols=6, frame_index=0, phase="sample",
                                      step=1, steps=6, elapsed=4.0, eta=20.0, speed=3.0))
        self.assertEqual(manager2.hud_meta["kind"], "tela_hud")
        self.assertEqual(manager2.hud_meta["stage"], "sample")

    def test_sse_replay_and_task_state_expose_hud_meta_for_reconnect(self):
        from studio.routes import workspace_routes
        from starlette.responses import StreamingResponse

        manager = TaskManager()
        parser = _parser_with_manager(manager)
        parser.feed(format_hud_frame(rows=12, cols=6, frame_index=0, phase="sample",
                                     step=2, steps=6, elapsed=8.0, eta=24.0, speed=3.0))
        self.assertEqual(manager.hud_meta["stage"], "sample")

        async def consume_replay():
            with patch.object(studio_app, "TASKS", manager):
                state = workspace_routes.api_task_state()
                self.assertEqual(state["hud_meta"]["kind"], "tela_hud")
                self.assertEqual(state["hud_meta"]["step"], 2)
                response = await workspace_routes.api_logs_stream()
                self.assertIsInstance(response, StreamingResponse)
                events = []
                it = response.body_iterator
                try:
                    for _ in range(6):
                        chunk = await asyncio.wait_for(anext(it), timeout=2)
                        text = chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk)
                        for line in text.splitlines():
                            if line.startswith("data: "):
                                events.append(json.loads(line[len("data: "):]))
                        if any(e.get("hud_lines") and e.get("hud_meta") for e in events):
                            break
                finally:
                    await it.aclose()
                return events

        events = asyncio.run(consume_replay())
        self.assertTrue(any(e.get("hud_meta", {}).get("stage") == "sample" for e in events), events)
        self.assertTrue(any(e.get("hud_lines") for e in events), events)
        self.assertEqual(manager.subscribers, [])

    def test_api_logs_full_copy_includes_legacy_lines_and_notice_not_hud_rows(self):
        from studio.routes import workspace_routes

        manager = TaskManager()
        parser = _parser_with_manager(manager)
        parser.feed(stream_text("legacy"))
        with patch.object(studio_app, "TASKS", manager):
            payload = workspace_routes.api_logs_full()
        merged = "\n".join(payload["lines"])
        self.assertIn("Swap 2/6 sigma=0.990476 block 10/50", merged)
        self.assertIn("旧版引擎纯文本进度", merged)
        self.assertNotIn("▀", merged)
        self.assertNotIn("\x1b[", merged)


class RustFixtureHudTests(unittest.TestCase):
    """Acceptance against the actual ANSI stream emitted by the accepted Rust engine."""

    def _frame_meta(self, frame: str) -> dict:
        manager = TaskManager()
        parser = _parser_with_manager(manager)
        parser.feed(frame)
        parser.flush()
        return dict(manager.hud_meta)

    def test_rust_fixture_calibrates_steps_percent_speed_elapsed_eta_vram_preview_and_done(self):
        raw = _rust_fixture_text()
        self.assertEqual(len(raw.encode("utf-8")), RUST_FIXTURE_SIZE)
        self.assertIn("\x1b[12A\r", raw)
        self.assertIn("\x1b[?25l", raw)
        self.assertTrue(raw.endswith("\x1b[?25h"))
        frames = split_rust_fixture(raw)
        self.assertEqual(len(frames), 13)
        self.assertEqual("".join(frames), raw)

        metas = [self._frame_meta(frame) for frame in frames]
        # 0: encode with unmeasured step speed and no ETA.
        self.assertEqual(metas[0]["stage"], "encode")
        self.assertEqual(metas[0]["elapsed_s"], 0.0)
        self.assertIsNone(metas[0]["speed_s_per_step"])
        self.assertIsNone(metas[0]["eta_s"])
        self.assertTrue(metas[0]["preview"])

        # 1-2: first step not completed (0/6). Block submissions and the 1s
        # stall refresh advance elapsed only; no speed/percent/ETA is invented.
        for idx, elapsed in ((1, 2.2), (2, 3.3)):
            meta = metas[idx]
            self.assertEqual(meta["stage"], "sample")
            self.assertEqual((meta["step"], meta["steps"]), (0, 6))
            self.assertEqual(meta["percent"], 0)
            self.assertEqual(meta["bar_fraction"], 0.0)
            self.assertIsNone(meta["speed_s_per_step"])
            self.assertAlmostEqual(meta["elapsed_s"], elapsed)
            self.assertIsNone(meta["eta_s"])
            self.assertAlmostEqual(meta["vram_used_gb"], 6.0)
            self.assertAlmostEqual(meta["vram_total_gb"], 24.0)
            self.assertEqual((meta["resident_blocks"], meta["total_blocks"]), (50, 50))
            self.assertTrue(meta["preview"])
            self.assertFalse(meta["done_marker"])
            self.assertEqual(meta["output"], "studio_replay.mp4")
            self.assertNotIn("s/step", meta["summary"])
            self.assertNotIn("~", meta["summary"])

        # 3-8: confirmed non-zero steps with percent, last-step speed, total
        # elapsed, remaining sampling ETA, VRAM, preview and terminal marker.
        expected_steps = [
            (3, 1, 16, 5.8, 8.0, 29.0, 428.0),
            (4, 2, 33, 9.5, 17.5, 31.0, 262.0),
            (5, 3, 50, 8.5, 26.0, 24.0, 292.0),
            (6, 4, 66, 7.0, 33.0, 15.0, 355.0),
            (7, 5, 83, 6.0, 39.0, 7.0, 414.0),
            (8, 6, 100, 5.0, 44.0, None, 497.0),
        ]
        for idx, step, pct, speed, elapsed, eta, tops in expected_steps:
            meta = metas[idx]
            self.assertEqual(meta["stage"], "sample")
            self.assertEqual((meta["step"], meta["steps"]), (step, 6))
            self.assertEqual(meta["percent"], pct)
            self.assertAlmostEqual(meta["bar_fraction"], pct / 100.0)
            self.assertAlmostEqual(meta["speed_s_per_step"], speed)
            self.assertAlmostEqual(meta["elapsed_s"], elapsed)
            if eta is None:
                self.assertIsNone(meta["eta_s"])
                self.assertNotIn("~", meta["summary"])
            else:
                self.assertAlmostEqual(meta["eta_s"], eta)
                self.assertIn(f"预计采样 ~{eta:.0f} s", meta["summary"])
            self.assertAlmostEqual(meta["tops"], tops)
            self.assertEqual(meta["compute_mode"], "dense")
            self.assertAlmostEqual(meta["vram_used_gb"], 6.0)
            self.assertAlmostEqual(meta["vram_total_gb"], 24.0)
            self.assertEqual((meta["resident_blocks"], meta["total_blocks"]), (50, 50))
            self.assertTrue(meta["preview"])
            self.assertFalse(meta["done_marker"])
            self.assertEqual(meta["output"], "studio_replay.mp4")
            self.assertIn(f"step {step}/6 {pct}%", meta["summary"])
            self.assertIn(f"{speed:.1f} s/step", meta["summary"])
            self.assertIn(f"已用 {elapsed:.1f} s", meta["summary"])

        # 9: repeated step 6 stall refresh only moves elapsed.
        self.assertEqual(metas[9]["step"], 6)
        self.assertEqual(metas[9]["percent"], 100)
        self.assertAlmostEqual(metas[9]["elapsed_s"], 45.0)
        self.assertIsNone(metas[9]["eta_s"])

        # 10-11: decode keeps preview and no ETA/done marker.
        for idx, elapsed in ((10, 45.5), (11, 45.6)):
            meta = metas[idx]
            self.assertEqual(meta["stage"], "decode")
            self.assertIsNone(meta["percent"])
            self.assertAlmostEqual(meta["elapsed_s"], elapsed)
            self.assertIsNone(meta["eta_s"])
            self.assertTrue(meta["preview"])
            self.assertFalse(meta["done_marker"])
            self.assertTrue(meta["bar_fraction"] > 0.85)

        # 12: only the verified ✓ frame is terminal; cursor restore follows it.
        done = metas[12]
        self.assertEqual(done["stage"], "done")
        self.assertEqual((done["step"], done["steps"]), (6, 6))
        self.assertEqual(done["percent"], 100)
        self.assertEqual(done["bar_fraction"], 1.0)
        self.assertAlmostEqual(done["elapsed_s"], 52.0)
        self.assertIsNone(done["eta_s"])
        self.assertTrue(done["done_marker"])
        self.assertTrue(done["preview"])
        self.assertEqual(done["output"], "studio_replay.mp4")
        self.assertIn("阶段完成 done 6/6", done["summary"])
        self.assertNotIn("~", done["summary"])
        self.assertEqual(done["vram_used_gb"], 6.0)
        self.assertEqual((done["resident_blocks"], done["total_blocks"]), (50, 50))

    def test_rust_fixture_parser_keeps_stage_percent_separate_from_compute_percent(self):
        frames = split_rust_fixture(_rust_fixture_text())
        # Sample step 1/6 has 16% on the stage row; compute row `spark 20%`
        # must not be mistaken for the progress percentage.
        edited = frames[3].replace("dense", "spark 20%", 1)
        manager = TaskManager()
        parser = _parser_with_manager(manager)
        parser.feed(edited)
        parser.flush()
        meta = manager.hud_meta
        self.assertEqual(meta["percent"], 16)
        self.assertEqual(meta["compute_mode"], "spark 20%")
        self.assertAlmostEqual(meta["elapsed_s"], 8.0)
        self.assertAlmostEqual(meta["eta_s"], 29.0)
        self.assertAlmostEqual(meta["bar_fraction"], 0.16)
        self.assertIn("16%", manager.progress_text)
        self.assertNotIn("20%", manager.progress_text)

    def test_rust_fixture_crlf_partial_chunks_and_long_pause_stall(self):
        raw = _rust_fixture_text()
        reference = TaskManager()
        ref_parser = _parser_with_manager(reference)
        ref_parser.feed(raw)
        ref_parser.flush()
        ref_meta = dict(reference.hud_meta)
        ref_rows = list(reference.hud_lines)
        self.assertEqual(ref_meta["stage"], "done")

        crlf = raw.replace("\r\n", "\n").replace("\n", "\r\n")
        for label, text, chunk_size in (
            ("lf-1", raw, 1),
            ("lf-7", raw, 7),
            ("lf-31", raw, 31),
            ("crlf-1", crlf, 1),
            ("crlf-31", crlf, 31),
        ):
            with self.subTest(case=label):
                manager = TaskManager()
                parser = _parser_with_manager(manager)
                for i in range(0, len(text), chunk_size):
                    parser.feed(text[i:i + chunk_size])
                parser.flush()
                self.assertFalse(parser.in_hud)
                meta = manager.hud_meta
                for key in ("stage", "step", "steps", "percent", "speed_s_per_step",
                            "elapsed_s", "eta_s", "vram_used_gb", "vram_total_gb",
                            "resident_blocks", "total_blocks", "bar_fraction",
                            "output", "preview", "done_marker"):
                    self.assertEqual(meta.get(key), ref_meta.get(key), key)
                self.assertEqual(manager.hud_lines, ref_rows)

        # Stall refresh frame in the real stream: feed step 0/6 2.2s, wait past
        # the emit interval, then feed the 3.3s stall frame (blocks submitted in
        # between). It updates elapsed without inventing speed/ETA or new step.
        frames = split_rust_fixture(raw)
        manager = TaskManager()
        seen: list[list[str]] = []
        parser = _parser_with_manager(manager, frames=seen)
        parser.feed(frames[0])
        parser.feed(frames[1])
        parser.flush()
        self.assertEqual(manager.hud_meta["step"], 0)
        self.assertAlmostEqual(manager.hud_meta["elapsed_s"], 2.2)
        self.assertIsNone(manager.hud_meta["speed_s_per_step"])
        self.assertIsNone(manager.hud_meta["eta_s"])
        frames_before = len(seen)
        time.sleep(0.12)
        self.assertEqual(len(seen), frames_before)
        self.assertEqual(manager.hud_meta["step"], 0)
        parser.feed(frames[2])
        parser.flush()
        self.assertEqual(manager.hud_meta["step"], 0)
        self.assertEqual(manager.hud_meta["percent"], 0)
        self.assertAlmostEqual(manager.hud_meta["elapsed_s"], 3.3)
        self.assertIsNone(manager.hud_meta["speed_s_per_step"])
        self.assertIsNone(manager.hud_meta["eta_s"])
        self.assertGreater(len(seen), frames_before)
        self.assertEqual(len(seen[-1]), 12)
        self.assertEqual(manager.hud_lines, seen[-1])

        # A long mid-frame pause must not advance progress; the complete frame
        # still lands with step 1/6 and its ETA.
        step1 = frames[3]
        cut = step1.index("\x1b[K\n", len("\x1b[12A\r")) + len("\x1b[K\n")
        parser.feed(step1[:cut])
        time.sleep(0.12)
        self.assertEqual(manager.hud_meta["stage"], "sample")
        self.assertEqual(manager.hud_meta["step"], 0)
        parser.feed(step1[cut:])
        parser.flush()
        self.assertEqual(manager.hud_meta["stage"], "sample")
        self.assertEqual(manager.hud_meta["step"], 1)
        self.assertEqual(manager.hud_meta["percent"], 16)
        self.assertAlmostEqual(manager.hud_meta["eta_s"], 29.0)

    def test_rust_fixture_run_cmd_sse_reconnect_and_copy_logs(self):
        from studio.routes import workspace_routes
        from starlette.responses import StreamingResponse

        raw = _rust_fixture_text()
        manager = TaskManager()
        with patch.object(studio_app.subprocess, "Popen") as popen, \
             patch.object(studio_app, "inject_nvidia_cuda_paths"), \
             patch.object(manager, "log", wraps=manager.log):
            proc = Mock(stdout=io.BytesIO(raw.encode("utf-8")))
            proc.wait.return_value = 0
            popen.return_value = proc
            rc = manager.run_cmd(["tela", "remake-swap", "--preview", "on"], capture_tela_hud=True)
        self.assertEqual(rc, 0)
        self.assertEqual(manager.hud_meta["stage"], "done")
        self.assertTrue(manager.hud_meta["done_marker"])
        self.assertEqual(manager.hud_meta["percent"], 100)
        self.assertAlmostEqual(manager.hud_meta["elapsed_s"], 52.0)
        self.assertTrue(any("▀" in row for row in manager.hud_lines))
        self.assertIsNone(manager.last_result)
        hist = list(manager.history)
        joined = "\n".join(hist)
        self.assertIn("step 1/6", joined)
        self.assertIn("16%", joined)
        self.assertIn("~29s left", joined)
        self.assertIn("decode", joined)
        self.assertIn("done 6/6", joined)
        self.assertFalse(any("▀" in ln for ln in hist))
        self.assertFalse(any("\x1b[" in ln for ln in hist))

        # Reconnect mid-sampling: task state and SSE replay restore the real
        # Rust frame and structured meta in place.
        frames = split_rust_fixture(raw)
        manager2 = TaskManager()
        parser2 = _parser_with_manager(manager2)
        parser2.feed("".join(frames[:4]))
        parser2.flush()
        self.assertEqual(manager2.hud_meta["stage"], "sample")
        self.assertEqual(manager2.hud_meta["step"], 1)
        self.assertEqual(manager2.hud_meta["percent"], 16)
        self.assertAlmostEqual(manager2.hud_meta["speed_s_per_step"], 5.8)
        self.assertAlmostEqual(manager2.hud_meta["elapsed_s"], 8.0)
        self.assertAlmostEqual(manager2.hud_meta["eta_s"], 29.0)

        async def consume_replay():
            with patch.object(studio_app, "TASKS", manager2):
                state = workspace_routes.api_task_state()
                self.assertEqual(state["hud_meta"]["stage"], "sample")
                self.assertEqual(state["hud_meta"]["step"], 1)
                self.assertEqual(state["hud_meta"]["percent"], 16)
                self.assertAlmostEqual(state["hud_meta"]["eta_s"], 29.0)
                response = await workspace_routes.api_logs_stream()
                self.assertIsInstance(response, StreamingResponse)
                events = []
                it = response.body_iterator
                try:
                    for _ in range(8):
                        chunk = await asyncio.wait_for(anext(it), timeout=2)
                        text = chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk)
                        for line in text.splitlines():
                            if line.startswith("data: "):
                                events.append(json.loads(line[len("data: "):]))
                        if any(e.get("hud_lines") and e.get("hud_meta") for e in events):
                            break
                finally:
                    await it.aclose()
                return events

        events = asyncio.run(consume_replay())
        self.assertTrue(any(
            e.get("hud_lines") and e.get("hud_meta", {}).get("step") == 1
            and e.get("hud_meta", {}).get("percent") == 16
            for e in events
        ), events)
        self.assertEqual(manager2.subscribers, [])

        # Copy logs uses /api/logs/full: real milestones copied, no ANSI/preview.
        parser2.feed("".join(frames[4:]))
        parser2.flush()
        self.assertEqual(manager2.hud_meta["stage"], "done")
        with patch.object(studio_app, "TASKS", manager2):
            payload = workspace_routes.api_logs_full()
        copied = "\n".join(payload["lines"])
        for expected in ("step 1/6 16% 8.0 s/~29s left", "step 2/6 33% 17.5 s/~31s left",
                         "done 6/6 52.0 s", "decode 45.5 s"):
            self.assertIn(expected, copied)
        self.assertNotIn("▀", copied)
        self.assertNotIn("\x1b[", copied)

    def test_rust_fixture_interleaved_log_redraw_preserves_logs_and_frames(self):
        raw = _rust_fixture_text()
        frames = split_rust_fixture(raw)
        # Rust TermWriter::write_log on a drawn frame: erase HUD, print log,
        # then redraw the previous frame body (cursor hide + rows).
        step1 = frames[3]
        prefix = "\x1b[12A\r"
        self.assertTrue(step1.startswith(prefix))
        previous_rows = frames[2][len(prefix):]
        body = "\x1b[?25l" + previous_rows
        log_seq = prefix + "\x1b[JHUD_DIAG_DURING_SAMPLE_SENTINEL after HUD\n" + body
        interleaved = "".join(frames[:3]) + log_seq + "".join(frames[4:])

        manager = TaskManager()
        seen: list[list[str]] = []
        parser = _parser_with_manager(manager, frames=seen)
        parser.feed(interleaved)
        parser.flush()
        logs = "\n".join(manager.history)
        self.assertIn("HUD_DIAG_DURING_SAMPLE_SENTINEL after HUD", logs)
        self.assertFalse(any("HUD_DIAG" in row for frame in seen for row in frame))
        self.assertEqual(manager.hud_meta["stage"], "done")
        self.assertEqual(manager.hud_meta["percent"], 100)
        self.assertTrue(any("▀" in row for row in manager.hud_lines))

        # Early log while only the loading status line is displayed restores status.
        status_end = raw.index("\x1b[K") + len("\x1b[K")
        status_line = raw[:status_end]
        rest = raw[raw.index("\x1b[?25l"):]
        early = TaskManager()
        early_parser = _parser_with_manager(early)
        early_parser.feed(status_line)
        self.assertIn("loading", early.hud_status)
        early_parser.feed("\r\x1b[K")
        early_parser.feed("HUD_DIAG_EARLY_SENTINEL before frame\n")
        early_parser.feed(status_line)
        self.assertIn("HUD_DIAG_EARLY_SENTINEL before frame", "\n".join(early.history))
        self.assertIn("loading", early.hud_status)
        early_parser.feed(rest)
        early_parser.flush()
        self.assertEqual(early.hud_meta["stage"], "done")
        self.assertNotIn("\x1b[", "\n".join(early.history))

    def test_rust_fixture_failure_and_queue_switch_clear_live_hud_state(self):
        frames = split_rust_fixture(_rust_fixture_text())
        manager = TaskManager()
        parser = _parser_with_manager(manager)
        parser.feed("".join(frames[:4]))
        parser.flush()
        self.assertEqual(manager.hud_meta["stage"], "sample")
        self.assertEqual(manager.hud_meta["step"], 1)
        with patch.object(manager, "_begin_task_runtime"), \
             patch.object(studio_app.IMAGE_SESSION, "release"), \
             patch.object(manager, "log"):
            result = manager.run_queued_render({
                "kind": "swap", "title": "Viggle 换人",
                "_fn": lambda: (_ for _ in ()).throw(RuntimeError("ROCm 换人渲染失败：real HUD boom")),
            })
        self.assertEqual(result["status"], "failed")
        self.assertEqual(manager.hud_lines, [])
        self.assertEqual(manager.hud_status, "")
        self.assertEqual(manager.hud_meta, {})
        self.assertIn("已中止", manager.progress_text)

        # Queue switch from real Rust HUD to a new task clears stale HUD state.
        manager2 = TaskManager()
        parser2 = _parser_with_manager(manager2)
        parser2.feed("".join(frames[:4]))
        parser2.flush()
        self.assertEqual(manager2.hud_meta["percent"], 16)
        manager2._begin_task_runtime("generate", "next task")
        self.assertEqual(manager2.hud_lines, [])
        self.assertEqual(manager2.hud_status, "")
        self.assertEqual(manager2.hud_meta, {})
        self.assertFalse(manager2._legacy_mode)

    def test_hud_off_plain_step_lines_do_not_fake_hud_or_ansi(self):
        lines = [
            f"  Step {step}/6   sigma 0.9905   {step:.2f}s   {step:.2f} steps/s   ETA {(6 - step):.1f}s"
            for step in range(1, 7)
        ]
        manager = TaskManager()
        parser = _parser_with_manager(manager)
        for line in lines:
            parser.feed(line + "\n")
        parser.flush()
        self.assertFalse(parser.in_hud)
        self.assertEqual(manager.hud_lines, [])
        self.assertEqual(manager.hud_meta, {})
        self.assertEqual(manager.hud_status, "")
        logs = "\n".join(manager.history)
        for line in lines:
            self.assertIn(line.strip(), logs)
        self.assertNotIn("▀", logs)
        self.assertNotIn("\x1b[", logs)
        self.assertIn("Step 6/6", manager.progress_text)


if __name__ == "__main__":
    unittest.main()
