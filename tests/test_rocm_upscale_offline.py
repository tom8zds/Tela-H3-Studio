"""Offline isolated Studio flow for ROCm standalone RelayVSR video upscale.

Real FastAPI app + queue + worker + HTTP routes on 127.0.0.1, real FFmpeg/ffprobe
with synthetic landscape/portrait clips, and a simulated tela executable that
enforces the Rust 74fac7e standalone RelayVSR flag whitelist. No model, GPU,
network, user configuration or real inference is used.
"""
import copy
import json
import os
import shutil
import socket
import stat
import subprocess
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import requests
import uvicorn

from studio import app as studio
from tests.test_rocm_upscale import FORBIDDEN_FLAGS, VU, validate_native_relay_argv

FAKE_TELA = r'''#!/usr/bin/env python3
import json, os, subprocess, sys
from pathlib import Path

argv = sys.argv
args = argv[1:]
if args[:1] == ["--version"]:
    print("tela 0.1.0-rocm")
    raise SystemExit(0)
if args[:1] == ["render"] and "--help" in args:
    print("fake tela render help")
    raise SystemExit(0)
if args[:1] == ["doctor"]:
    print(json.dumps({
        "backend": "rocm",
        "gpu": {"name": "Simulated Radeon gfx1100", "arch": "gfx1100", "device": 0,
                "vram_total_mb": 16384, "vram_free_mb": 15000,
                "driver_version": 0, "runtime_version": 0, "support": "native"},
        "gpus": [{"device": 0, "name": "Simulated Radeon gfx1100", "arch": "gfx1100",
                  "vram_total_mb": 16384, "vram_free_mb": 15000}],
        "capabilities": {
            "inpaint": True, "dit_quant": ["w4a8", "int8"], "upscale": False,
            "video_upscale": json.loads(os.environ["FAKE_TELA_VU_JSON"]),
        },
        "models": {"roots": [], "write_dir": "", "checkpoints": []},
        "host": {"ram_total_mb": 65536, "ram_avail_mb": 50000, "os": "linux"},
        "assets": {"presets": []},
        "spill": {"dir": "", "writable": True},
        "cache": {"subdirs": []},
    }))
    raise SystemExit(0)
if args[:1] != ["render"]:
    print("fake tela: unsupported args", args, file=sys.stderr)
    raise SystemExit(2)

ALLOWED = {"--models", "-i", "--input", "--ref", "--upscaler", "-o", "--output",
           "--out", "--vae", "--device", "--seed", "--vram-budget", "--ram-budget",
           "--ffmpeg", "--ffprobe", "--crf", "--pix-fmt"}
SINGLE = {"-i", "--input", "--ref", "--upscaler", "-o", "--output", "--out", "--vae",
          "--device", "--seed", "--vram-budget", "--ram-budget", "--ffmpeg",
          "--ffprobe", "--crf", "--pix-fmt"}
MODS = {"x2", "x4", "detail", "interval", "quant", "vae", "seed"}
seen = set()
vals = {}
i = 1
while i < len(args):
    key = args[i]
    if not key.startswith("-") or key not in ALLOWED:
        print(f"unsupported option: {key}", file=sys.stderr)
        raise SystemExit(2)
    if i + 1 >= len(args) or args[i + 1].startswith("--"):
        print(f"missing value for {key}", file=sys.stderr)
        raise SystemExit(2)
    val = args[i + 1]
    if key in SINGLE:
        if key in seen:
            print(f"duplicate option: {key}", file=sys.stderr)
            raise SystemExit(2)
        seen.add(key)
    vals[key] = val
    i += 2
if not {"-i", "--upscaler", "-o"} <= seen:
    print("missing required -i/--upscaler/-o", file=sys.stderr)
    raise SystemExit(2)
for bad in ("--preview", "--spill-dir", "--gpu-limit", "--prompt", "--checkpoint"):
    if bad in args:
        print(f"unsupported option: {bad}", file=sys.stderr)
        raise SystemExit(2)
spec = vals["--upscaler"]
toks = spec.split(":")
base, mods = toks[0], toks[1:]
scale = 2
for tok in mods:
    if tok in ("x2", "x4"):
        scale = int(tok[1:])
    elif "=" in tok:
        mk, mv = tok.split("=", 1)
        if mk not in MODS:
            print(f"unknown modifier: {tok}", file=sys.stderr)
            raise SystemExit(2)
        if mk == "detail" and not (0.0 <= float(mv) <= 1.0):
            raise SystemExit(2)
        if mk == "interval" and int(mv) < 1:
            raise SystemExit(2)
        if mk == "quant" and mv not in ("auto", "int8", "bf16", "fp16"):
            raise SystemExit(2)
    else:
        print(f"unknown modifier: {tok}", file=sys.stderr)
        raise SystemExit(2)
in_path = Path(vals["-i"])
out_path = Path(vals["-o"])
if not in_path.is_file():
    print("input not found", in_path, file=sys.stderr)
    raise SystemExit(2)
if out_path.suffix.lower() != ".mp4":
    print("output must be .mp4", file=sys.stderr)
    raise SystemExit(2)
if out_path.resolve() == in_path.resolve():
    print("output equals input", file=sys.stderr)
    raise SystemExit(2)
ffmpeg = vals["--ffmpeg"]
capture = os.environ.get("FAKE_TELA_CAPTURE", "")
if capture:
    Path(capture).write_text(json.dumps({
        "argv": argv,
        "parsed": vals,
        "spec": spec,
        "scale": scale,
        "input_exists": True,
        "env": {k: os.environ.get(k) for k in ("TELA_PREVIEW_PROTO", "FAKE_TELA_CAPTURE")},
    }), encoding="utf-8")
sys.stdout.write("RelayVSR loading model\n")
sys.stdout.flush()
proc = subprocess.run([
    ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(in_path),
    "-vf", f"scale=iw*{scale}:ih*{scale}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-shortest", str(out_path),
], capture_output=True, text=True)
if proc.returncode != 0:
    print(proc.stderr, file=sys.stderr)
    raise SystemExit(proc.returncode)
sys.stdout.write("RelayVSR 100% done\n")
sys.stdout.flush()
raise SystemExit(0)
'''


class RocmUpscaleOfflineTests(unittest.TestCase):
    @staticmethod
    def _media_tool(name):
        found = shutil.which(name)
        if found:
            return found
        home = Path.home() / ".local/state/tela-rocm-rust/studio-media-tools/node_modules"
        pkg = "@ffmpeg-installer/linux-x64" if name == "ffmpeg" else "@ffprobe-installer/linux-x64"
        cand = home / pkg / name
        return str(cand) if cand.is_file() else ""

    def setUp(self):
        self.ffmpeg, self.ffprobe = self._media_tool("ffmpeg"), self._media_tool("ffprobe")
        if not self.ffmpeg or not self.ffprobe:
            self.skipTest("real ffmpeg/ffprobe not available")
        self._tmp = tempfile.TemporaryDirectory(prefix="rocm upscale offline-")
        self.root = Path(self._tmp.name)
        self.bin_dir = self.root / "bin with space"
        self.out_dir = self.root / "outputs"
        for sub in ("uploads", "upscales", "videos", "images", "cache"):
            (self.out_dir / sub).mkdir(parents=True, exist_ok=True)
        self.bin_dir.mkdir(parents=True)
        tela = self.bin_dir / "tela"
        tela.write_text(FAKE_TELA, encoding="utf-8")
        tela.chmod(tela.stat().st_mode | stat.S_IXUSR)
        for name, target in (("ffmpeg", self.ffmpeg), ("ffprobe", self.ffprobe)):
            (self.bin_dir / name).symlink_to(target)
        self.models_dir = self.root / "models with space"
        self.ckpt_x2 = self.models_dir / "diffusion_models" / "relayvsr_x2_lightx2v_int8_convrot.safetensors"
        self.ckpt_x4 = self.models_dir / "diffusion_models" / "relayvsr_x4_lightx2v_bf16.safetensors"
        self.vae_x2 = self.models_dir / "vae" / "relayvsr_flash_vae_x2_fp32.safetensors"
        self.vae_x4 = self.models_dir / "vae" / "relayvsr_flash_vae_x4_fp32.safetensors"
        for f in (self.ckpt_x2, self.ckpt_x4, self.vae_x2, self.vae_x4):
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"simulated weight placeholder")
        self.cfg_file = self.root / "studio_config.json"
        self.cfg_file.write_text(json.dumps({
            "models_dir": str(self.models_dir), "comfyui_fallback": False, "gpu_device": 0,
            "auto_check_update": False, "llm_auto_analyze": False,
            "ram_budget_mode": "off",
        }), encoding="utf-8")
        self.capture = self.root / "tela_capture.json"
        self.sources = self.root / "sources with space"
        self.sources.mkdir()
        self.landscape = self.sources / "landscape clip with space.mp4"
        self.portrait = self.sources / "portrait clip with space.mp4"
        self._make_clip(self.landscape, 320, 180)
        self._make_clip(self.portrait, 180, 320)
        self.server = None

    def tearDown(self):
        if self.server is not None:
            self.server.should_exit = True
            if getattr(self, "_thread", None):
                self._thread.join(timeout=5)
        self._tmp.cleanup()

    def _make_clip(self, path, width, height):
        cmd = [
            self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc=size={width}x{height}:rate=24:duration=1.0",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=1.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-t", "1.0", str(path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        meta = self._probe(path)
        self.assertEqual((meta["width"], meta["height"]), (width, height), meta)
        self.assertTrue(meta["has_audio"], meta)

    def _probe(self, path):
        out = subprocess.run([
            self.ffprobe, "-v", "error", "-print_format", "json", "-show_format",
            "-show_streams", str(path),
        ], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        data = json.loads(out.stdout or "{}")
        streams = data.get("streams", [])
        v = next((s for s in streams if s.get("codec_type") == "video"), {})
        a = next((s for s in streams if s.get("codec_type") == "audio"), {})
        return {
            "width": int(v.get("width") or 0), "height": int(v.get("height") or 0),
            "has_audio": bool(a), "codec": v.get("codec_name", ""),
            "duration": float((data.get("format") or {}).get("duration") or 0),
        }

    def _fake_scan(self, models_path=None, gpu_cc=0, extra_roots=None, tela_version="", **_kw):
        return copy.deepcopy({
            "available_dit": [], "available_text_encoders": [], "catalog": [],
            "available_loras": [], "available_image_vaes": [],
            "available_upscalers": [
                {"filename": self.ckpt_x2.name, "abs_path": str(self.ckpt_x2),
                 "family": "relayvsr", "variant": "x2", "scale_factor": 2,
                 "precision": "int8", "supports_bf16_optout": False,
                 "compatible": True, "from_fallback": False, "folder": "diffusion_models"},
                {"filename": self.ckpt_x4.name, "abs_path": str(self.ckpt_x4),
                 "family": "relayvsr", "variant": "x4", "scale_factor": 4,
                 "precision": "bf16", "supports_bf16_optout": True,
                 "compatible": True, "from_fallback": False, "folder": "diffusion_models"},
            ],
            "available_upscaler_vaes": [
                {"filename": self.vae_x2.name, "abs_path": str(self.vae_x2),
                 "family": "relayvsr", "upscale_factor": 2, "from_fallback": False},
                {"filename": self.vae_x4.name, "abs_path": str(self.vae_x4),
                 "family": "relayvsr", "upscale_factor": 4, "from_fallback": False},
            ],
            "available_latent_upscalers": [], "available_controlnets": [], "available_dials": [],
            "available_refmods": [], "available_dwd_adapters": [],
            "incompatible_dit": [], "has_h3_image_dit": False,
            "has_viggle_remake_swap": False, "has_viggle_remake_edit": False,
            "ready_for_image": False, "ready_for_video": False, "ready_for_swap": False,
            "ready_for_upscale": False, "core_ready": False,
        })

    def _start(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        cfg = uvicorn.Config(studio.app, host="127.0.0.1", port=port, log_level="error", access_log=False)
        server = uvicorn.Server(cfg)
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        self.server, self._thread = server, thread
        self.base = f"http://127.0.0.1:{port}"
        self.session = requests.Session()
        self.session.trust_env = False
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                r = self.session.get(self.base + "/api/status", timeout=1)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
            time.sleep(0.1)
        self.fail("isolated Studio did not start")

    def _enter_isolated(self, stack):
        old_route = next(r for r in studio.app.routes if getattr(r, "path", None) == "/outputs")
        old_route_dir = old_route.app.directory
        old_route_dirs = list(old_route.app.all_directories)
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
        stack.enter_context(patch.object(studio, "TASKS", tasks))
        stack.enter_context(patch.object(studio, "TASK_HISTORY", history))
        stack.enter_context(patch.object(studio, "QUEUE_CTRL", queue))
        stack.enter_context(patch.dict(studio._DOCTOR_CACHE, clear=True))
        stack.enter_context(patch.dict(studio._ROCm_BINARY_CACHE, clear=True))
        stack.enter_context(patch.dict(studio._GPU_LIVE_CACHE, clear=True))
        stack.enter_context(patch.dict(os.environ, {
            "FAKE_TELA_CAPTURE": str(self.capture),
            "FAKE_TELA_VU_JSON": json.dumps(VU),
        }))
        old_route.app.directory = str(self.out_dir)
        old_route.app.all_directories = [str(self.out_dir)]
        return old_route, old_route_dir, old_route_dirs

    def _upload(self, source):
        resp = self.session.post(
            self.base + "/api/upload",
            files={"file": (source.name, source.read_bytes(), "video/mp4")},
            timeout=10,
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertTrue(data.get("path"))
        self.assertTrue(data["meta"]["has_audio"], data)
        self.assertEqual(data["meta"]["width"] in (320, 180), True)
        return data

    def _wait_history(self, item_re=None):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            hist = self.session.get(self.base + "/api/history?kind=upscale", timeout=5).json()
            items = [it for it in hist["items"] if it.get("status") in ("done", "failed", "canceled")]
            for it in items:
                if item_re is None or item_re(it):
                    return it
            time.sleep(0.15)
        self.fail("queue task did not finish")

    def _payload(self, input_path, *, upscaler="relayvsr", scale=2, quant="int8",
                 out_name="", detail=0.8, interval=10, crf=18, pix_fmt="yuv444p",
                 seed=42, extra_args=""):
        return {
            "input_path": input_path, "upscaler": upscaler, "scale": scale, "quant": quant,
            "detail": detail, "interval": interval, "color_fix": "lab", "batch_size": 0,
            "overlap": 2, "tile": 0, "tile_overlap": 64, "noise": 1.0, "crf": crf,
            "pix_fmt": pix_fmt, "seed": seed, "out_name": out_name, "batch_count": 1,
            "batch_seed_mode": "random", "extra_args": extra_args,
        }

    def _preview(self, payload):
        resp = self.session.post(
            self.base + "/api/preview-cmd",
            json={"task": "upscale", "mode": "pro", "fresh": True, "params": payload},
            timeout=10,
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    def test_http_preview_and_queue_execute_landscape_x2_and_portrait_x4(self):
        stack = ExitStack()
        old_route = old_route_dir = old_route_dirs = None
        try:
            old_route, old_route_dir, old_route_dirs = self._enter_isolated(stack)
            status = self._start()
            env = status["env"]
            self.assertEqual(env["doctor"]["backend"], "rocm")
            self.assertTrue(env["doctor"]["hip_device_ok"])
            self.assertIn("video_upscale", env["doctor"]["capabilities"])
            self.assertEqual(env["doctor"]["capabilities"]["video_upscale"]["scales"], [2, 4])
            self.assertTrue(status["models"]["ready_for_upscale"])
            self.assertEqual(status["models"]["rocm_upscale_ready_scales"], [2, 4])
            self.assertEqual(status["models"]["rocm_upscale_supported_scales"], [2, 4])

            # Same entrypoint as reviewer/UI: real HTTP upload + preview-cmd.
            land = self._upload(self.landscape)
            self.assertIn(" ", land["path"])
            preview = self._preview(self._payload(
                land["path"], out_name="landscape out with space.mp4"))
            self.assertEqual(preview["conflicts"], [])
            self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
            import shlex
            display_argv = shlex.split(preview["cmd_display"])
            validate_native_relay_argv(display_argv)
            for forbidden in ("--preview", "--spill-dir", "--gpu-limit", "--prompt", "--checkpoint"):
                self.assertNotIn(forbidden, preview["cmd_display"])
            self.assertIn("--upscaler", preview["cmd_display"])
            self.assertEqual(preview["effective"]["upscaler_family"], "relayvsr")

            submit = self.session.post(
                self.base + "/api/generate/upscale",
                json=self._payload(land["path"], out_name="landscape out with space.mp4"),
                timeout=10,
            )
            self.assertEqual(submit.status_code, 200, submit.text)
            self.assertTrue(submit.json()["ok"])
            item = self._wait_history(lambda it: it.get("result", {}).get("name", "").startswith("landscape out"))
            self.assertEqual(item["status"], "done", item)
            result = item["result"]
            self.assertEqual(result["size"], "640x360")
            self.assertEqual(result["seed"], 42)
            out_url = result["url"]
            out_file = Path(result["path"])
            self.assertTrue(out_file.is_file())
            served = self.session.get(self.base + out_url, timeout=10)
            self.assertEqual(served.status_code, 200)
            self.assertGreater(len(served.content), 1000)
            out_meta = self._probe(out_file)
            self.assertEqual((out_meta["width"], out_meta["height"]), (640, 360), out_meta)
            self.assertTrue(out_meta["has_audio"], out_meta)
            cap = json.loads(self.capture.read_text(encoding="utf-8"))
            validate_native_relay_argv(cap["argv"])
            self.assertEqual(cap["scale"], 2)
            self.assertEqual(cap["parsed"]["-i"], land["path"])
            self.assertEqual(cap["parsed"]["-o"], str(out_file))
            self.assertIn(" ", cap["parsed"]["-i"])
            self.assertIn(" ", cap["parsed"]["-o"])
            self.assertNotIn("--preview", cap["argv"])
            self.assertFalse(FORBIDDEN_FLAGS & set(cap["argv"]))
            meta = json.loads(out_file.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["kind"], "upscale")
            self.assertEqual(meta["upscaler_family"], "relayvsr")
            self.assertEqual(meta["size"], "640x360")
            self.assertEqual(meta["params"]["detail"], 0.8)
            self.assertEqual(meta["params"]["interval"], 10)
            self.assertEqual(meta["params"]["crf"], 18)
            self.assertEqual(meta["params"]["pix_fmt"], "yuv444p")
            self.assertEqual(meta["params"]["seed"], 42)

            # Portrait source with openly-declared x4 weight + VAE.
            port = self._upload(self.portrait)
            preview4 = self._preview(self._payload(
                port["path"], upscaler="relayvsr-x4", scale=4, out_name="portrait out with space.mp4"))
            self.assertEqual(preview4["conflicts"], [])
            self.assertTrue(preview4["readiness"]["ready"], preview4["readiness"])
            validate_native_relay_argv(shlex.split(preview4["cmd_display"]))
            self.assertIn(":x4", preview4["cmd_display"])
            submit4 = self.session.post(
                self.base + "/api/generate/upscale",
                json=self._payload(port["path"], upscaler="relayvsr-x4", scale=4,
                                   out_name="portrait out with space.mp4"),
                timeout=10,
            )
            self.assertEqual(submit4.status_code, 200, submit4.text)
            item4 = self._wait_history(lambda it: it.get("result", {}).get("name", "").startswith("portrait out"))
            self.assertEqual(item4["status"], "done", item4)
            self.assertEqual(item4["result"]["size"], "720x1280")
            pfile = Path(item4["result"]["path"])
            pmeta = self._probe(pfile)
            self.assertEqual((pmeta["width"], pmeta["height"]), (720, 1280), pmeta)
            self.assertTrue(pmeta["has_audio"], pmeta)
            cap4 = json.loads(self.capture.read_text(encoding="utf-8"))
            validate_native_relay_argv(cap4["argv"])
            self.assertEqual(cap4["scale"], 4)
            self.assertIn(":x4", cap4["spec"])
            self.assertEqual(cap4["parsed"]["-i"], port["path"])
            self.assertIn(" ", cap4["parsed"]["-o"])

            # Explicit conflicts are readable and blocked through HTTP.
            bad_extra = self._preview(self._payload(land["path"], extra_args="--preview on"))
            self.assertTrue(bad_extra["conflicts"])
            msg = next(c["message"] for c in bad_extra["conflicts"] if c["id"] == "rocm_video_upscale_extra")
            self.assertIn("--preview on", msg)
            self.assertFalse(bad_extra["readiness"]["ready"])
            rejected = self.session.post(
                self.base + "/api/generate/upscale",
                json=self._payload(land["path"], extra_args="--preview on"),
                timeout=10,
            )
            self.assertGreaterEqual(rejected.status_code, 400, rejected.text)
            self.assertIn("--preview", rejected.text)
            img = self._preview(self._payload(str(self.root / "still.png")))
            self.assertIn("rocm_video_upscale_input", {c["id"] for c in img["conflicts"]})
            self.assertFalse(img["readiness"]["ready"])
            seedvr = self._preview(self._payload(land["path"], upscaler="seedvr2-3b"))
            self.assertIn("rocm_video_upscale_engine", {c["id"] for c in seedvr["conflicts"]})
            self.assertFalse(seedvr["readiness"]["ready"])
        finally:
            if old_route is not None:
                old_route.app.directory = old_route_dir
                old_route.app.all_directories = old_route_dirs
            stack.close()


if __name__ == "__main__":
    unittest.main()
