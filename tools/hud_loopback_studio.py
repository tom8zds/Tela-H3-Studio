#!/usr/bin/env python3
"""Isolated loopback Studio server for HUD UI acceptance (no real models/GPU/network).

Starts the real FastAPI Studio app on 127.0.0.1 with a simulated `remake-swap`
engine process that emits realistic HUD/legacy streams from tools/replay_tela_hud.py.
Prints one JSON line with `base`, upload fixture paths, capture/scenario files,
then serves until SIGINT/SIGTERM.

Example:
  python3 tools/hud_loopback_studio.py --engine new --delay-ms 220 --crlf
  python3 tools/hud_loopback_studio.py --engine legacy --delay-ms 120
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import stat
import sys
import tempfile
import threading
import time
from unittest.mock import patch

import uvicorn

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from studio import app as studio  # noqa: E402

FAKE_TELA = r'''#!__PYTHON__
import json, os, sys, time
from pathlib import Path
REPO = Path(__file__).resolve()
ROOT = os.environ.get("HUD_LOOP_REPO", "")
if ROOT and ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tools.replay_tela_hud import emit

argv = sys.argv[1:]
if argv[:1] == ["--version"]:
    print("tela 0.5.3-rocm")
    raise SystemExit(0)
if argv[:1] == ["render"] and "--help" in argv:
    print("fake tela render help")
    raise SystemExit(0)
if argv[:1] == ["doctor"]:
    engine = os.environ.get("HUD_LOOP_ENGINE", "new")
    caps = {
        "swap": True,
        "swap_engines": [e for e in os.environ.get("HUD_LOOP_SWAP_ENGINES", "viggle_swap,ref2va,viggle_edit").split(",") if e],
        "swap_cli": "remake-swap",
        "swap_attention": ["bf16", "bf16-wmma", "int8", "ck-int8-tiled"],
        "inpaint": True,
        "dit_quant": ["w4a8", "int8"],
    }
    if engine == "new":
        caps["video_hud_v1"] = True
        caps["video_preview"] = True
    print(json.dumps({
        "backend": "rocm",
        "gpu": {"name": "Simulated Radeon gfx1100", "arch": "gfx1100", "device": 0,
                "vram_total_mb": 16384, "vram_free_mb": 15000,
                "driver_version": 0, "runtime_version": 0, "support": "native"},
        "gpus": [{"device": 0, "name": "Simulated Radeon gfx1100", "arch": "gfx1100",
                  "vram_total_mb": 16384, "vram_free_mb": 15000}],
        "capabilities": caps,
        "models": {"roots": [], "write_dir": "", "checkpoints": []},
        "host": {"ram_total_mb": 65536, "ram_avail_mb": 50000, "os": "linux"},
        "assets": {"presets": []},
        "spill": {"dir": "", "writable": True},
        "cache": {"subdirs": []},
    }))
    raise SystemExit(0)
if argv[:1] == ["remake-swap"]:
    stage = argv[argv.index("--stage") + 1] if "--stage" in argv else ""
    preview_val = argv[argv.index("--preview") + 1] if "--preview" in argv else None
    cap = os.environ.get("HUD_LOOP_CAPTURE", "")
    if cap:
        Path(cap).write_text(json.dumps({
            "argv": argv, "stage": stage, "preview": preview_val, "cwd": os.getcwd(),
            "scenario": Path(os.environ.get("HUD_LOOP_SCENARIO_FILE", "")).read_text(encoding="utf-8").strip()
            if os.environ.get("HUD_LOOP_SCENARIO_FILE") and Path(os.environ.get("HUD_LOOP_SCENARIO_FILE")).exists() else "",
        }), encoding="utf-8")
    if stage != "render":
        print("Swap 0/6 check ok")
        raise SystemExit(0)
    sf = os.environ.get("HUD_LOOP_SCENARIO_FILE", "")
    scen = Path(sf).read_text(encoding="utf-8").strip() if sf and Path(sf).exists() else "new"
    delay = int(os.environ.get("HUD_LOOP_DELAY_MS", "160"))
    chunk = int(os.environ.get("HUD_LOOP_CHUNK_SIZE", "0"))
    crlf = os.environ.get("HUD_LOOP_CRLF", "0") == "1"
    if scen in ("new", "new_crlf", "failure"):
        if preview_val == "off" and scen in ("new", "new_crlf"):
            # `--preview off` disables the ANSI HUD; the engine still writes
            # ordinary line-oriented Step progress (no cursor/preview bytes).
            for step in range(1, 7):
                if delay:
                    time.sleep(delay / 1000.0)
                elapsed = step * 1.0
                remaining = (6 - step) * 1.0
                sys.stderr.write(
                    f"  Step {step}/6   sigma 0.9905   {elapsed:.2f}s   "
                    f"{step / elapsed:.2f} steps/s   ETA {remaining:.1f}s\n"
                )
                sys.stderr.flush()
        else:
            emit(sys.stderr, mode="new", delay_ms=delay, pause_between_events=True,
                 steps=6, rows=12, cols=6, crlf=(crlf or scen == "new_crlf"), chunk_size=chunk)
    elif scen in ("rust", "rust_crlf", "rust_chunk", "rust_failure"):
        fixture = os.environ.get("HUD_LOOP_RUST_FIXTURE", "")
        if not fixture or not Path(fixture).is_file():
            sys.stderr.write("fake tela: rust fixture missing\n")
            sys.stderr.flush()
            raise SystemExit(2)
        if preview_val == "off":
            for step in range(1, 7):
                if delay:
                    time.sleep(delay / 1000.0)
                elapsed = step * 1.0
                remaining = (6 - step) * 1.0
                sys.stderr.write(
                    f"  Step {step}/6   sigma 0.9905   {elapsed:.2f}s   "
                    f"{step / elapsed:.2f} steps/s   ETA {remaining:.1f}s\n"
                )
                sys.stderr.flush()
        else:
            from tools.replay_tela_hud import emit_rust_fixture
            emit_rust_fixture(
                sys.stderr, fixture, delay_ms=delay,
                crlf=(crlf or scen == "rust_crlf"),
                chunk_size=(chunk or (29 if scen == "rust_chunk" else 0)),
            )
    elif scen == "legacy":
        emit(sys.stdout, mode="legacy", delay_ms=delay, pause_between_events=True)
    elif scen == "legacy_wrapped":
        emit(sys.stdout, mode="legacy", delay_ms=delay, pause_between_events=True, wrap_legacy=True)
    else:
        sys.stderr.write("fake tela: unknown scenario " + scen + "\n")
        sys.stderr.flush()
        raise SystemExit(2)
    if scen in ("failure", "rust_failure"):
        sys.stderr.write("fake tela: render failed after HUD\n")
        sys.stderr.flush()
        raise SystemExit(1)
    size = argv[argv.index("--size") + 1]
    frames = int(argv[argv.index("--frames") + 1])
    out = Path(argv[argv.index("-o") + 1])
    w, h = map(int, size.split("x"))
    meta = {"width": w, "height": h, "nb_frames": frames,
            "duration": frames / 24.0, "has_audio": True}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"fake_media": meta}), encoding="utf-8")
    raise SystemExit(0)
print("fake tela: unsupported args", argv)
raise SystemExit(2)
'''

FAKE_FFMPEG = r'''#!/usr/bin/env python3
import json, re, sys
from pathlib import Path
args = sys.argv[1:]
if "-version" in args:
    print("ffmpeg version fake-offline")
    raise SystemExit(0)
if "-encoders" in args:
    print(" V....D libx264              H.264")
    print(" V....D libx265              H.265")
    print(" A....D aac                  AAC")
    raise SystemExit(0)
out = Path(args[-1])
vf = args[args.index("-vf") + 1] if "-vf" in args else ""
if "-frames:v" in args:
    frames = int(args[args.index("-frames:v") + 1])
elif "-t" in args:
    frames = max(1, int(round(float(args[args.index("-t") + 1]) * 24)))
else:
    frames = 24
m = re.search(r"scale=(\d+):(\d+)", vf)
w, h = map(int, m.groups()) if m else (736, 1312)
meta = {"width": w, "height": h, "nb_frames": frames,
        "duration": frames / 24.0, "has_audio": True}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"fake_media": meta}), encoding="utf-8")
'''

FAKE_FFPROBE = r'''#!/usr/bin/env python3
import json, sys
from pathlib import Path
if "-version" in sys.argv[1:]:
    print("ffprobe version fake-offline")
    raise SystemExit(0)
p = Path(sys.argv[-1])
try:
    meta = json.loads(p.read_text(encoding="utf-8"))["fake_media"]
except Exception:
    meta = {"width": 0, "height": 0, "nb_frames": 0, "duration": 0, "has_audio": False}
streams = []
if meta.get("width"):
    streams.append({"codec_type": "video", "width": meta["width"], "height": meta["height"],
                    "nb_frames": str(meta["nb_frames"]), "r_frame_rate": "24/1"})
if meta.get("has_audio"):
    streams.append({"codec_type": "audio"})
print(json.dumps({"streams": streams, "format": {"duration": str(meta.get("duration", 0))}}))
'''


class LoopbackHarness:
    def __init__(self, engine: str = "new", delay_ms: int = 160, crlf: bool = False,
                 chunk_size: int = 0, scenario: str = "new", rust_fixture: str = "",
                 preview_mode: str = "auto"):
        self.engine = engine
        self.delay_ms = delay_ms
        self.crlf = crlf
        self.chunk_size = chunk_size
        self.scenario = scenario
        self.rust_fixture = rust_fixture
        self.preview_mode = preview_mode
        self._stack = contextlib.ExitStack()
        self.server = None

    def _fake_scan(self, models_path=None, gpu_cc=0, extra_roots=None, tela_version="", **_kw):
        models = self.models_dir
        return copy.deepcopy({
            "available_dit": [
                {"filename": "viggle-remake-swap-int4.safetensors",
                 "abs_path": str(models / "diffusion_models" / "viggle-remake-swap-int4.safetensors"),
                 "role": "remake_swap", "precision": "int4", "compatible": True, "size_gb": 8.0},
                {"filename": "viggle-remake-edit-int4.safetensors",
                 "abs_path": str(models / "diffusion_models" / "viggle-remake-edit-int4.safetensors"),
                 "role": "remake_edit", "precision": "int4", "compatible": True, "size_gb": 8.0},
                {"filename": "minimax-h3-ref2va-int4.safetensors",
                 "abs_path": str(models / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors"),
                 "role": "ref2va", "precision": "int4", "compatible": True, "size_gb": 8.0},
            ],
            "available_text_encoders": [
                {"filename": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                 "abs_path": str(models / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
                 "precision": "int8", "size_gb": 27.1, "label": "Qwen3-VL INT8", "is_official": True},
            ],
            "catalog": [
                {"id": "video_vae_int8", "installed": True,
                 "abs_path": str(models / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors")},
                {"id": "audio_vae_fp32", "installed": True,
                 "abs_path": str(models / "vae" / "minimax_h3_audio_vae_fp32.safetensors")},
            ],
            "available_loras": [
                {"filename": "pika_h3_flex_ref2va_v1_bf16.safetensors",
                 "abs_path": str(models / "loras" / "pika_h3_flex_ref2va_v1_bf16.safetensors"),
                 "role": "ref2va", "size_gb": 1.96, "from_fallback": False},
            ],
            "available_image_vaes": [], "available_upscalers": [],
            "available_latent_upscalers": [], "available_controlnets": [], "available_dials": [],
            "available_refmods": [], "available_dwd_adapters": [],
            "incompatible_dit": [], "has_h3_image_dit": False,
            "has_viggle_remake_swap": True, "has_viggle_remake_edit": True,
            "ready_for_image": False, "ready_for_video": False, "ready_for_swap": True,
            "ready_for_upscale": False, "core_ready": True,
            "qwen_tokenizer_dir": str(self.tok_dir),
            "swap_ready_engines": ["ref2va", "viggle_swap", "viggle_edit"],
            "swap_engine_status": {e: {"ready": True, "missing": []} for e in ("ref2va", "viggle_swap", "viggle_edit")},
        })

    def prepare(self):
        self.root = Path(tempfile.mkdtemp(prefix=".hud-loop-", dir=REPO))
        self.bin_dir = self.root / "bin"
        self.out_dir = self.root / "outputs"
        for sub in ("uploads", "swaps", "videos", "images", "upscales", "cache"):
            (self.out_dir / sub).mkdir(parents=True, exist_ok=True)
        self.bin_dir.mkdir()
        for name, body in (("tela", FAKE_TELA.replace("__PYTHON__", sys.executable)),
                           ("ffmpeg", FAKE_FFMPEG), ("ffprobe", FAKE_FFPROBE)):
            p = self.bin_dir / name
            p.write_text(body, encoding="utf-8")
            p.chmod(p.stat().st_mode | stat.S_IXUSR)
        self.models_dir = self.root / "models"
        self.tok_dir = self.models_dir / "text_encoders" / "qwen25_tokenizer"
        self.tok_dir.mkdir(parents=True)
        (self.tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
        (self.tok_dir / "merges.txt").write_text("", encoding="utf-8")
        self.pika_lora = self.models_dir / "loras" / "pika_h3_flex_ref2va_v1_bf16.safetensors"
        self.pika_lora.parent.mkdir(parents=True, exist_ok=True)
        self.pika_lora.write_bytes(b"pika lora")
        for rel in ("diffusion_models/viggle-remake-swap-int4.safetensors",
                    "diffusion_models/viggle-remake-edit-int4.safetensors",
                    "diffusion_models/minimax-h3-ref2va-int4.safetensors",
                    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                    "vae/minimax_h3_video_vae_int8_convrot.safetensors",
                    "vae/minimax_h3_audio_vae_fp32.safetensors"):
            fp = self.models_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(b"fake")
        self.cfg_file = self.root / "studio_config.json"
        self.cfg_file.write_text(json.dumps({
            "models_dir": str(self.models_dir), "comfyui_fallback": False, "gpu_device": 0,
            "auto_check_update": False, "llm_auto_analyze": False, "preview_mode": self.preview_mode,
        }), encoding="utf-8")
        self.capture = self.root / "tela_capture.json"
        self.scenario_file = self.root / "scenario.txt"
        self.scenario_file.write_text(self.scenario, encoding="utf-8")
        self.role = self.out_dir / "uploads" / "role.png"
        self.role.write_bytes(b"\x89PNG\r\n\x1a\nfakepng")
        self.guide = self.out_dir / "uploads" / "guide.mp4"
        meta = {"width": 736, "height": 1312, "nb_frames": 107,
                "duration": 107 / 24.0, "has_audio": True}
        self.guide.write_text(json.dumps({"fake_media": meta}), encoding="utf-8")

        old_route = next(r for r in studio.app.routes if getattr(r, "path", None) == "/outputs")
        self.old_route = old_route
        self.old_route_dir = old_route.app.directory
        self.old_route_dirs = list(old_route.app.all_directories)
        stack = self._stack
        stack.enter_context(patch.object(studio, "BIN_DIR", self.bin_dir))
        stack.enter_context(patch.object(studio, "TELA_EXE", self.bin_dir / "tela"))
        stack.enter_context(patch.object(studio, "OUTPUT_DIR", self.out_dir))
        stack.enter_context(patch.object(studio, "UPLOAD_DIR", self.out_dir / "uploads"))
        stack.enter_context(patch.object(studio, "CONFIG_FILE", self.cfg_file))
        stack.enter_context(patch.object(studio, "RECIPES_FILE", self.root / "recipes.json"))
        stack.enter_context(patch.object(studio, "PROMPTS_FILE", self.root / "prompts.json"))
        stack.enter_context(patch.object(studio, "TASK_HISTORY_FILE", self.root / "history.json"))
        stack.enter_context(patch.object(studio, "DEBUG_LOG_FILE", self.out_dir / "latest_debug.log"))
        stack.enter_context(patch.object(studio, "scan_models_directory", side_effect=self._fake_scan))
        tasks = studio.TaskManager()
        history = studio.TaskHistoryStore(self.root / "history.json", max_items=50)
        queue = studio.BatchQueueController(
            history_store=history, run_render_item=tasks.run_queued_render,
            on_queue_change=studio._broadcast_queue_change, max_remote_pending=20,
        )
        self.tasks = tasks
        stack.enter_context(patch.object(studio, "TASKS", tasks))
        stack.enter_context(patch.object(studio, "TASK_HISTORY", history))
        stack.enter_context(patch.object(studio, "QUEUE_CTRL", queue))
        stack.enter_context(patch.dict(studio._DOCTOR_CACHE, clear=True))
        stack.enter_context(patch.dict(studio._ROCm_BINARY_CACHE, clear=True))
        stack.enter_context(patch.dict(studio._GPU_LIVE_CACHE, clear=True))
        stack.enter_context(patch.dict(os.environ, {
            "HUD_LOOP_REPO": str(REPO),
            "HUD_LOOP_ENGINE": self.engine,
            "HUD_LOOP_CAPTURE": str(self.capture),
            "HUD_LOOP_SCENARIO_FILE": str(self.scenario_file),
            "HUD_LOOP_SWAP_ENGINES": "viggle_swap,ref2va,viggle_edit",
            "HUD_LOOP_DELAY_MS": str(self.delay_ms),
            "HUD_LOOP_CHUNK_SIZE": str(self.chunk_size),
            "HUD_LOOP_CRLF": "1" if self.crlf else "0",
            "HUD_LOOP_RUST_FIXTURE": self.rust_fixture or os.environ.get("HUD_RUST_FIXTURE", ""),
        }))
        old_route.app.directory = str(self.out_dir)
        old_route.app.all_directories = [str(self.out_dir)]

    def start(self):
        self.prepare()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        cfg = uvicorn.Config(studio.app, host="127.0.0.1", port=port, log_level="error", access_log=False)
        self.server = uvicorn.Server(cfg)
        self.server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        base = f"http://127.0.0.1:{port}"
        import requests
        session = requests.Session()
        session.trust_env = False
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                r = session.get(base + "/api/status", timeout=1)
                if r.status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(0.1)
        else:
            raise RuntimeError("isolated Studio did not start")
        info = {
            "base": base,
            "engine": self.engine,
            "role_path": str(self.role),
            "guide_path": str(self.guide),
            "capture_path": str(self.capture),
            "scenario_file": str(self.scenario_file),
            "root": str(self.root),
            "delay_ms": self.delay_ms,
            "preview_mode": self.preview_mode,
        }
        print(json.dumps(info), flush=True)
        return info

    def stop(self):
        if self.server is not None:
            self.server.should_exit = True
            try:
                self.thread.join(timeout=5)
            except Exception:
                pass
        try:
            self._stack.close()
        finally:
            if hasattr(self, "old_route") and self.old_route is not None:
                try:
                    self.old_route.app.directory = self.old_route_dir
                    self.old_route.app.all_directories = self.old_route_dirs
                except Exception:
                    pass
            if hasattr(self, "root") and self.root.exists():
                shutil.rmtree(self.root, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=("new", "legacy"), default="new")
    ap.add_argument("--scenario", default="new")
    ap.add_argument("--delay-ms", type=int, default=160)
    ap.add_argument("--crlf", action="store_true")
    ap.add_argument("--chunk-size", type=int, default=0)
    ap.add_argument("--rust-fixture", default="")
    ap.add_argument("--preview-mode", choices=("auto", "linear", "taeh3_12", "taeh3_24", "off"),
                    default="auto")
    args = ap.parse_args(argv)
    harness = LoopbackHarness(engine=args.engine, delay_ms=args.delay_ms,
                              crlf=args.crlf, chunk_size=args.chunk_size, scenario=args.scenario,
                              rust_fixture=args.rust_fixture, preview_mode=args.preview_mode)
    stop_event = threading.Event()

    def _handle(signum, frame):
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)
    try:
        harness.start()
        while not stop_event.is_set():
            time.sleep(0.2)
    finally:
        harness.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
