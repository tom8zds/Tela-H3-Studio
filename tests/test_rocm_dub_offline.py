"""Offline isolated Studio flow for ROCm lossless video dub (Video Dub).

Real FastAPI app + queue + worker + HTTP routes on 127.0.0.1, real FFmpeg/ffprobe
with synthetic H.264 MP4/MOV clips (with/without original audio), and a simulated
tela executable enforcing the ROCm `tela render --dub` CLI contract. No model,
GPU, network, user configuration or real inference is used.
"""
import copy
import json
import os
import shlex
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
    arch = os.environ.get("FAKE_TELA_ARCH", "gfx1100")
    caps = json.loads(os.environ["FAKE_TELA_DUB_JSON"])
    caps.setdefault("dit_quant", ["w4a8", "int8"])
    print(json.dumps({
        "backend": "rocm",
        "gpu": {"name": f"Simulated Radeon {arch}", "arch": arch, "device": 0,
                "vram_total_mb": 16384, "vram_free_mb": 15000,
                "driver_version": 0, "runtime_version": 0, "support": "native"},
        "gpus": [{"device": 0, "name": f"Simulated Radeon {arch}", "arch": arch,
                  "vram_total_mb": 16384, "vram_free_mb": 15000}],
        "capabilities": caps,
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

ALLOWED = {"--dub", "--prompt", "--prompt-neg", "--audio", "--size", "--checkpoint",
           "--models", "--text-encoder", "--video-vae", "--audio-vae", "--tokenizer",
           "--steps", "--cfg", "--shift", "--seed", "--sampler", "--quant", "--device",
           "--ram-budget", "--vram-budget", "--ffmpeg", "--ffprobe", "-o"}
REQUIRED = {"--dub", "--prompt", "--audio", "--checkpoint", "--models", "--text-encoder",
            "--video-vae", "--audio-vae", "--tokenizer", "--steps", "--cfg", "--shift",
            "--seed", "--sampler", "--ffmpeg", "--ffprobe", "-o"}
seen = {}
i = 1
while i < len(args):
    key = args[i]
    if not key.startswith("-") or key not in ALLOWED:
        print(f"unsupported option: {key}", file=sys.stderr)
        raise SystemExit(2)
    if key in seen:
        print(f"duplicate option: {key}", file=sys.stderr)
        raise SystemExit(2)
    if i + 1 >= len(args):
        print(f"missing value for {key}", file=sys.stderr)
        raise SystemExit(2)
    val = args[i + 1]
    if val.startswith("--") and val in ALLOWED:
        print(f"missing value for {key}", file=sys.stderr)
        raise SystemExit(2)
    seen[key] = val
    i += 2
missing = sorted(REQUIRED - set(seen))
if missing:
    print(f"missing required options: {' '.join(missing)}", file=sys.stderr)
    raise SystemExit(2)
if seen["--audio"] != "generate":
    print("--audio only supports generate", file=sys.stderr)
    raise SystemExit(2)
if seen["--sampler"] not in ("auto", "euler"):
    print("--sampler only supports auto|euler", file=sys.stderr)
    raise SystemExit(2)
if "--size" in seen:
    try:
        sw, sh = map(int, seen["--size"].split("x"))
    except ValueError:
        print("bad --size", file=sys.stderr)
        raise SystemExit(2)
    if sw % 32 or sh % 32 or not (64 <= sw <= 4096 and 64 <= sh <= 4096):
        print("bad --size grid", file=sys.stderr)
        raise SystemExit(2)
if "--quant" in seen and not seen["--quant"].startswith("attn="):
    print("bad --quant", file=sys.stderr)
    raise SystemExit(2)

src = Path(seen["--dub"])
out = Path(seen["-o"])
if not src.is_file():
    print("source not found", src, file=sys.stderr)
    raise SystemExit(2)
if src.suffix.lower() not in (".mp4", ".mov", ".m4v"):
    print("source must be local MP4/MOV/M4V", file=sys.stderr)
    raise SystemExit(2)
if out.suffix.lower() != ".mp4":
    print("output must be .mp4", file=sys.stderr)
    raise SystemExit(2)
if out.exists():
    print("output must not exist", out, file=sys.stderr)
    raise SystemExit(2)
if not Path(seen["--models"]).is_dir():
    print("models dir missing", file=sys.stderr)
    raise SystemExit(2)
for key in ("--checkpoint", "--text-encoder", "--video-vae", "--audio-vae"):
    if not Path(seen[key]).is_file():
        print(f"asset missing for {key}: {seen[key]}", file=sys.stderr)
        raise SystemExit(2)
tok = Path(seen["--tokenizer"])
if not (tok / "vocab.json").is_file() or not (tok / "merges.txt").is_file():
    print("tokenizer files missing", file=sys.stderr)
    raise SystemExit(2)
ffmpeg, ffprobe = seen["--ffmpeg"], seen["--ffprobe"]
if not Path(ffmpeg).is_file() or not Path(ffprobe).is_file():
    print("ffmpeg/ffprobe missing", file=sys.stderr)
    raise SystemExit(2)

def read_prompt(value, label):
    if value.startswith("@"):
        p = Path(value[1:])
        if not p.is_file():
            print(f"{label} file missing", file=sys.stderr)
            raise SystemExit(2)
        text = p.read_text(encoding="utf-8").strip()
    else:
        text = value.strip()
    if not text:
        print(f"{label} empty", file=sys.stderr)
        raise SystemExit(2)
    if len(text.split()) > 512:
        print(f"{label} exceeds 512 tokens", file=sys.stderr)
        raise SystemExit(2)
    return text

prompt_text = read_prompt(seen["--prompt"], "prompt")
neg_text = read_prompt(seen["--prompt-neg"], "prompt-neg") if "--prompt-neg" in seen else ""
try:
    cfg_val = float(seen["--cfg"])
except ValueError:
    print("bad cfg", file=sys.stderr)
    raise SystemExit(2)
if cfg_val < 1.0:
    print("cfg must be >= 1", file=sys.stderr)
    raise SystemExit(2)
if cfg_val > 1.0 and not neg_text:
    print("cfg > 1 requires --prompt-neg", file=sys.stderr)
    raise SystemExit(2)
if cfg_val == 1.0 and neg_text:
    print("cfg == 1 forbids --prompt-neg", file=sys.stderr)
    raise SystemExit(2)
try:
    shift_v, shift_a = map(float, seen["--shift"].split("/"))
    if shift_v <= 0 or shift_a <= 0:
        raise ValueError
except ValueError:
    print("bad shift", file=sys.stderr)
    raise SystemExit(2)
try:
    seed_val = int(seen["--seed"])
    if seed_val < -1:
        raise ValueError
    int(seen["--steps"])
except ValueError:
    print("bad seed/steps", file=sys.stderr)
    raise SystemExit(2)

proc = subprocess.run([
    ffprobe, "-v", "error", "-print_format", "json", "-show_format",
    "-show_streams", str(src),
], capture_output=True, text=True)
if proc.returncode != 0:
    print(proc.stderr, file=sys.stderr)
    raise SystemExit(2)
probe = json.loads(proc.stdout or "{}")
vstream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), None)
if not vstream or vstream.get("codec_name") not in ("h264", "hevc"):
    print("source must be H.264/HEVC", file=sys.stderr)
    raise SystemExit(2)
fmt = probe.get("format") or {}
try:
    start = float(vstream.get("start_time") or fmt.get("start_time") or 0.0)
except (TypeError, ValueError):
    start = 0.0
if abs(start) > 0.1:
    print("source start_time must be ~0", file=sys.stderr)
    raise SystemExit(2)
try:
    dur = float(fmt.get("duration") or vstream.get("duration") or 0.0)
except (TypeError, ValueError):
    dur = 0.0
if dur <= 0:
    print("source duration missing", file=sys.stderr)
    raise SystemExit(2)

capture = os.environ.get("FAKE_TELA_CAPTURE", "")
if capture:
    Path(capture).write_text(json.dumps({
        "argv": argv,
        "parsed": seen,
        "prompt_text": prompt_text,
        "prompt_neg_text": neg_text,
        "source_codec": vstream.get("codec_name"),
        "source_has_audio": any(s.get("codec_type") == "audio" for s in probe.get("streams", [])),
        "source_duration": dur,
        "env": {k: os.environ.get(k) for k in (
            "TELA_VIDEO_PROFILE", "TELA_VIDEO_GPU_EVENTS", "FAKE_TELA_CAPTURE")},
    }, ensure_ascii=False), encoding="utf-8")

sys.stdout.write("Video Dub loading audio model\n")
sys.stdout.flush()
if os.environ.get("FAKE_TELA_FAIL") == "1":
    out.write_bytes(b"partial corrupt output from failed run")
    print("simulated audio model failure", file=sys.stderr)
    raise SystemExit(3)

if os.environ.get("FAKE_TELA_NO_AUDIO") == "1":
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
           "-map", "0:v:0", "-c:v", "copy", str(out)]
else:
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-f", "lavfi", "-i", f"sine=frequency=660:sample_rate=32000:duration={dur}",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-ar", "32000", "-ac", "2",
        "-t", f"{dur}", str(out),
    ]
proc = subprocess.run(cmd, capture_output=True, text=True)
if proc.returncode != 0:
    print(proc.stderr, file=sys.stderr)
    raise SystemExit(proc.returncode)
sys.stdout.write("Video Dub 100% done\n")
sys.stdout.flush()
raise SystemExit(0)
'''


class RocmDubOfflineTests(unittest.TestCase):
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
        self._tmp = tempfile.TemporaryDirectory(prefix="rocm dub offline-")
        self.root = Path(self._tmp.name)
        self.bin_dir = self.root / "bin with space"
        self.out_dir = self.root / "outputs with space"
        for sub in ("uploads", "videos", "images", "cache"):
            (self.out_dir / sub).mkdir(parents=True, exist_ok=True)
        self.bin_dir.mkdir(parents=True)
        tela = self.bin_dir / "tela"
        tela.write_text(FAKE_TELA, encoding="utf-8")
        tela.chmod(tela.stat().st_mode | stat.S_IXUSR)
        for name, target in (("ffmpeg", self.ffmpeg), ("ffprobe", self.ffprobe)):
            (self.bin_dir / name).symlink_to(target)
        self.models_dir = self.root / "模型 models with space"
        self.tok_dir = self.models_dir / "text_encoders" / "qwen25_tokenizer"
        self.tok_dir.mkdir(parents=True)
        (self.tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
        (self.tok_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        self.ckpt = self.models_dir / "diffusion_models" / "minimax-h3-fl2va-int4.safetensors"
        self.ref_ckpt = self.models_dir / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors"
        self.text_enc = self.models_dir / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
        self.video_vae = self.models_dir / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors"
        self.audio_vae = self.models_dir / "vae" / "minimax_h3_audio_vae_fp32.safetensors"
        for f in (self.ckpt, self.ref_ckpt, self.text_enc, self.video_vae, self.audio_vae):
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"simulated weight placeholder")
        self.cfg_file = self.root / "studio_config.json"
        self.cfg_file.write_text(json.dumps({
            "models_dir": str(self.models_dir), "comfyui_fallback": False, "gpu_device": 0,
            "auto_check_update": False, "llm_auto_analyze": False,
            "vram_budget_mode": "recommended", "ram_budget_mode": "off",
        }), encoding="utf-8")
        self.capture = self.root / "tela_capture.json"
        self.sources = self.root / "sources with space"
        self.sources.mkdir()
        self.mp4_source = self.sources / "voice source with space.mp4"
        self.mov_source = self.sources / "silent clip with space.mov"
        self._make_clip(self.mp4_source, 320, 180, with_audio=True, fmt="mp4")
        self._make_clip(self.mov_source, 256, 144, with_audio=False, fmt="mov")
        self.server = None

    def tearDown(self):
        if self.server is not None:
            self.server.should_exit = True
            if getattr(self, "_thread", None):
                self._thread.join(timeout=5)
        self._tmp.cleanup()

    def _make_clip(self, path, width, height, *, with_audio, fmt):
        cmd = [
            self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc=size={width}x{height}:rate=24:duration=1.0",
        ]
        if with_audio:
            cmd += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=1.0"]
        cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
        if with_audio:
            cmd += ["-c:a", "aac", "-b:a", "64k"]
        else:
            cmd += ["-an"]
        cmd += ["-t", "1.0", "-f", fmt, str(path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        meta = self._probe(path)
        self.assertEqual((meta["width"], meta["height"]), (width, height), meta)
        self.assertEqual(meta["codec"], "h264", meta)
        self.assertEqual(meta["has_audio"], with_audio, meta)
        self.assertEqual(meta["nb_frames"], 24, meta)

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
        try:
            nb = int(v.get("nb_frames") or 0)
        except (TypeError, ValueError):
            nb = 0
        return {
            "width": int(v.get("width") or 0), "height": int(v.get("height") or 0),
            "has_audio": bool(a), "codec": v.get("codec_name", ""),
            "nb_frames": nb,
            "duration": float((data.get("format") or {}).get("duration") or 0),
            "audio_codec": a.get("codec_name", ""),
            "audio_sample_rate": int(a.get("sample_rate") or 0),
            "audio_channels": int(a.get("channels") or 0),
            "video_start": float(v.get("start_time") or 0),
        }

    def _packets(self, path, stream="v:0"):
        proc = subprocess.run([
            self.ffmpeg, "-v", "error", "-i", str(path), "-map", f"0:{stream}",
            "-c", "copy", "-f", "framemd5", "-",
        ], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        packets = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            self.assertGreaterEqual(len(parts), 6, line)
            packets.append((parts[4], parts[5]))
        self.assertTrue(packets)
        return packets

    def _fake_scan(self, models_path=None, gpu_cc=0, extra_roots=None, tela_version="", **_kw):
        return copy.deepcopy({
            "available_dit": [
                {"filename": "viggle-remake-swap-int4.safetensors", "role": "remake_swap",
                 "precision": "int4", "rocm_video_int4": False},
                {"filename": self.ref_ckpt.name, "abs_path": str(self.ref_ckpt),
                 "role": "ref2va", "precision": "int4", "rocm_video_int4": True},
                {"filename": self.ckpt.name, "abs_path": str(self.ckpt),
                 "role": "fl2va", "precision": "int4", "rocm_video_int4": True},
            ],
            "available_text_encoders": [
                {"filename": self.text_enc.name, "abs_path": str(self.text_enc),
                 "precision": "int8"},
                {"filename": "qwen3vl_int4.safetensors", "precision": "int4"},
            ],
            "catalog": [
                {"id": "video_vae_int8", "installed": True, "abs_path": str(self.video_vae)},
                {"id": "audio_vae_fp32", "installed": True, "abs_path": str(self.audio_vae)},
            ],
            "available_loras": [],
            "available_image_vaes": [],
            "available_upscalers": [], "available_upscaler_vaes": [],
            "available_latent_upscalers": [], "available_controlnets": [], "available_dials": [],
            "available_refmods": [], "available_dwd_adapters": [],
            "incompatible_dit": [], "has_h3_image_dit": False,
            "has_viggle_remake_swap": False, "has_viggle_remake_edit": False,
            "ready_for_image": False, "ready_for_video": True, "ready_for_swap": False,
            "ready_for_upscale": False, "core_ready": True,
            "qwen_tokenizer_dir": str(self.tok_dir),
        })

    def _set_engine(self, *, video_dub=True, validated=False, arch="gfx1100"):
        caps = {
            "video": True, "text_to_video": True, "video_audio": True,
            "video_attention": ["bf16", "bf16-wmma", "int8", "ck-int8-tiled", "ck-sol-tiled"],
            "inpaint": True,
        }
        if video_dub:
            caps["video_dub"] = True
            caps["video_dub_device_validated"] = bool(validated)
        os.environ["FAKE_TELA_DUB_JSON"] = json.dumps(caps)
        os.environ["FAKE_TELA_ARCH"] = arch
        studio._DOCTOR_CACHE.clear()
        studio._DOCTOR_CACHE.update({"ts": 0.0, "models_dir": None, "device": -1, "data": None})
        studio._GPU_LIST_CACHE.clear()
        studio._GPU_LIST_CACHE.update({"ts": 0.0, "cuda_vis": None, "gpus": None})
        studio._ROCm_BINARY_CACHE.clear()
        studio._ROCm_BINARY_CACHE.update({"path": None, "is_rocm": None})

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
        stack.enter_context(patch.dict(studio._GPU_LIST_CACHE, clear=True))
        stack.enter_context(patch.dict(studio._ROCm_BINARY_CACHE, clear=True))
        stack.enter_context(patch.dict(studio._GPU_LIVE_CACHE, clear=True))
        stack.enter_context(patch.dict(os.environ, {
            "FAKE_TELA_CAPTURE": str(self.capture),
            "FAKE_TELA_DUB_JSON": "{}",
            "FAKE_TELA_ARCH": "gfx1100",
        }))
        self._set_engine()
        old_route.app.directory = str(self.out_dir)
        old_route.app.all_directories = [str(self.out_dir)]
        return old_route, old_route_dir, old_route_dirs

    def _upload(self, source, expected_audio):
        resp = self.session.post(
            self.base + "/api/upload",
            files={"file": (source.name, source.read_bytes(), "video/mp4" if source.suffix == ".mp4" else "video/quicktime")},
            timeout=10,
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertTrue(data.get("path"))
        self.assertIn(" ", data["path"])
        self.assertEqual(data["meta"]["has_audio"], expected_audio, data)
        return data

    def _payload(self, source_path, *, prompt="雨夜街道的环境声与脚步", out_name="dub out.mp4",
                 cfg=1.0, prompt_neg="", steps=0, seed=42, audio_mode="generate", **extra):
        data = {
            "prompt": prompt, "video_submode": "dub", "dub_video": source_path,
            "audio_mode": audio_mode, "aspect": "16:9", "mp": "0.98", "seconds": 1,
            "seed": seed, "steps": steps, "cfg": cfg, "prompt_neg": prompt_neg,
            "sampler": "auto", "lora": "none", "checkpoint": "auto",
            "text_encoder": "", "out_name": out_name, "batch_count": 1,
        }
        data.update(extra)
        return data

    def _preview(self, payload):
        resp = self.session.post(
            self.base + "/api/preview-cmd",
            json={"task": "video", "mode": "pro", "fresh": True, "params": payload},
            timeout=10,
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    def _submit(self, payload):
        return self.session.post(self.base + "/api/generate/video", json=payload, timeout=10)

    def _wait_history(self, item_name=None):
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            hist = self.session.get(self.base + "/api/history?kind=video", timeout=5).json()
            items = [it for it in hist["items"] if it.get("status") in ("done", "failed", "canceled")]
            for it in items:
                if item_name is None:
                    return it
                if (it.get("result") or {}).get("name") == item_name:
                    return it
                if (it.get("params") or {}).get("out_name") == item_name:
                    return it
                if item_name in str(it.get("title") or ""):
                    return it
            time.sleep(0.15)
        self.fail(f"queue task did not finish: {item_name}")

    def test_standard_entry_mp4_with_audio_replaces_track_losslessly(self):
        stack = ExitStack()
        old_route = old_route_dir = old_route_dirs = None
        try:
            old_route, old_route_dir, old_route_dirs = self._enter_isolated(stack)
            status = self._start()
            self.assertEqual(status["env"]["doctor"]["backend"], "rocm")
            self.assertTrue(status["env"]["doctor"]["capabilities"]["video_dub"])
            self.assertFalse(status["env"]["doctor"]["capabilities"]["video_dub_device_validated"])

            upload = self._upload(self.mp4_source, expected_audio=True)
            prompt = "雨夜街道的环境声与脚步，旁白清晰"
            payload = self._payload(upload["path"], prompt=prompt, out_name="dub out with space.mp4")
            preview = self._preview(payload)
            self.assertEqual(preview["conflicts"], [], preview)
            self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
            self.assertIn("--dub", preview["cmd_display"])
            self.assertIn("--audio generate", preview["cmd_display"])
            preview_argv = shlex.split(preview["cmd_display"])
            self.assertEqual(preview["effective"]["video_submode"], "dub")
            self.assertEqual(preview["effective"]["rocm_workflow"], "Video Dub")
            self.assertIs(preview["effective"]["video_dub_device_validated"], False)
            self.assertIn("-c:v copy", preview["vram_plan"]["summary"])
            self.assertIn("尚未实机验证", preview["vram_plan"]["summary"])
            self.assertNotIn("--lora", preview_argv)
            self.assertNotIn("--extend", preview_argv)

            submit = self._submit(payload)
            self.assertEqual(submit.status_code, 200, submit.text)
            self.assertTrue(submit.json()["ok"])
            item = self._wait_history("dub out with space.mp4")
            self.assertEqual(item["status"], "done", item)
            result = item["result"]
            self.assertEqual(result["size"], "320x180")
            self.assertEqual(result["seconds"], 1.0)
            self.assertEqual(result["seed"], 42)
            self.assertIs(result["rocm_video_dub"], True)
            self.assertIs(result["video_dub_device_validated"], False)
            self.assertEqual(result["dub_source"], upload["path"])
            self.assertEqual(result["video_copy"], "copy")
            out_file = Path(result["path"])
            self.assertEqual(out_file, self.out_dir / "videos" / "dub out with space.mp4")
            self.assertTrue(out_file.is_file())
            self.assertIn(" ", str(out_file))
            served = self.session.get(self.base + result["url"], timeout=10)
            self.assertEqual(served.status_code, 200)
            self.assertGreater(len(served.content), 1000)

            src_meta = self._probe(self.mp4_source)
            out_meta = self._probe(out_file)
            self.assertEqual(out_meta["codec"], "h264", out_meta)
            self.assertEqual((out_meta["width"], out_meta["height"]), (320, 180), out_meta)
            self.assertEqual((out_meta["audio_codec"], out_meta["audio_sample_rate"], out_meta["audio_channels"]),
                             ("aac", 32000, 2), out_meta)
            self.assertAlmostEqual(out_meta["duration"], src_meta["duration"], delta=0.12)
            # Packet-level lossless video: identical encoded packet list, container/audio replaced.
            self.assertEqual(self._packets(out_file, "v:0"), self._packets(self.mp4_source, "v:0"))
            self.assertNotEqual(self._packets(out_file, "a:0"), self._packets(self.mp4_source, "a:0"))

            cap = json.loads(self.capture.read_text(encoding="utf-8"))
            argv = cap["argv"]
            parsed = cap["parsed"]
            self.assertEqual(argv[0], str(self.bin_dir / "tela"))
            self.assertEqual(argv[1], "render")
            self.assertEqual(parsed["--dub"], upload["path"])
            self.assertIn(" ", parsed["--dub"])
            self.assertTrue(parsed["--prompt"].startswith("@"))
            self.assertEqual(cap["prompt_text"], prompt)
            self.assertEqual(cap["prompt_neg_text"], "")
            self.assertEqual(parsed["--audio"], "generate")
            self.assertEqual(parsed["--models"], str(self.models_dir))
            self.assertEqual(parsed["--checkpoint"], str(self.ckpt))
            self.assertEqual(parsed["--text-encoder"], str(self.text_enc))
            self.assertEqual(parsed["--video-vae"], str(self.video_vae))
            self.assertEqual(parsed["--audio-vae"], str(self.audio_vae))
            self.assertEqual(parsed["--tokenizer"], str(self.tok_dir))
            self.assertEqual(parsed["--ffmpeg"], str(self.bin_dir / "ffmpeg"))
            self.assertEqual(parsed["--ffprobe"], str(self.bin_dir / "ffprobe"))
            self.assertEqual(parsed["-o"], str(out_file))
            self.assertIn(" ", parsed["-o"])
            self.assertEqual(parsed["--steps"], "25")
            self.assertEqual(parsed["--sampler"], "euler")
            self.assertEqual(parsed["--shift"], "6/3")
            self.assertEqual(parsed["--cfg"], "1")
            self.assertEqual(parsed["--seed"], "42")
            self.assertNotIn("--prompt-neg", parsed)
            self.assertNotIn("--size", parsed)
            self.assertEqual(cap["env"]["TELA_VIDEO_PROFILE"], "1")
            forbidden = {"--frames", "--extend", "--canvas", "--mask", "--ref", "--first-frame",
                         "--last-frame", "--lora", "--video-preset", "--step-cache", "--knots",
                         "--spark", "--upscaler", "--latent-upscaler", "--controlnet", "--shots"}
            self.assertFalse(forbidden & set(argv), forbidden & set(argv))
            self.assertIn("--dub", argv)
            self.assertEqual(argv[argv.index("--audio") + 1], "generate")

            meta = json.loads(out_file.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["kind"], "video")
            self.assertTrue(meta["rocm_video_dub"])
            self.assertFalse(meta["video_dub_device_validated"])
            self.assertEqual(meta["dub_source"], upload["path"])
            self.assertEqual(meta["video_copy"], "copy")
            self.assertEqual(meta["dub_audio_mode"], "generate")
            self.assertEqual(meta["rocm_workflow"], "Video Dub")
            self.assertEqual(meta["prompt"], prompt)
            self.assertEqual(meta["params"]["video_submode"], "dub")
            self.assertEqual(meta["params"]["dub_video"], upload["path"])
            self.assertEqual(meta["params"]["audio_mode"], "generate")
            self.assertIn("packet", meta["dub_note"])
            self.assertIn("尚未实机验证", meta["dub_note"])
        finally:
            if old_route is not None:
                old_route.app.directory = old_route_dir
                old_route.app.all_directories = old_route_dirs
            stack.close()

    def test_mov_silent_cfg_neg_gate_and_failure_cleanup(self):
        stack = ExitStack()
        old_route = old_route_dir = old_route_dirs = None
        try:
            old_route, old_route_dir, old_route_dirs = self._enter_isolated(stack)
            self._start()
            upload = self._upload(self.mov_source, expected_audio=False)
            self.assertTrue(upload["path"].endswith(".mov"))
            prompt = "安静的室内环境，细微衣料摩擦声"
            neg = "噪声 杂音 爆音"
            payload = self._payload(
                upload["path"], prompt=prompt, prompt_neg=neg, cfg=2.5, steps=8,
                shift="5.5/2.5", out_name="配音 成片 with space.mp4",
            )
            preview = self._preview(payload)
            self.assertEqual(preview["conflicts"], [], preview)
            self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
            submit = self._submit(payload)
            self.assertEqual(submit.status_code, 200, submit.text)
            item = self._wait_history("配音 成片 with space.mp4")
            self.assertEqual(item["status"], "done", item)
            result = item["result"]
            out_file = Path(result["path"])
            self.assertEqual(out_file.name, "配音 成片 with space.mp4")
            self.assertTrue(out_file.is_file())
            out_meta = self._probe(out_file)
            self.assertEqual(out_meta["codec"], "h264", out_meta)
            self.assertEqual((out_meta["width"], out_meta["height"]), (256, 144), out_meta)
            self.assertEqual((out_meta["audio_codec"], out_meta["audio_sample_rate"], out_meta["audio_channels"]),
                             ("aac", 32000, 2), out_meta)
            self.assertEqual(self._packets(out_file, "v:0"), self._packets(self.mov_source, "v:0"))
            cap = json.loads(self.capture.read_text(encoding="utf-8"))
            parsed = cap["parsed"]
            self.assertEqual(cap["prompt_text"], prompt)
            self.assertEqual(cap["prompt_neg_text"], neg)
            self.assertTrue(parsed["--prompt-neg"].startswith("@"))
            self.assertEqual(parsed["--cfg"], "2.5")
            self.assertEqual(parsed["--steps"], "8")
            self.assertEqual(parsed["--shift"], "5.5/2.5")
            self.assertEqual(parsed["--dub"], upload["path"])
            # Non-ASCII output is staged to an ASCII cache path, moved to final path, stage cleaned.
            staged = Path(parsed["-o"])
            self.assertNotEqual(staged, out_file)
            self.assertFalse(staged.exists())
            self.assertIn("cache", staged.parts)
            served = self.session.get(self.base + result["url"], timeout=10)
            self.assertEqual(served.status_code, 200)

            # Readable HTTP rejections from the standard preview/queue entry.
            bad_audio = self._preview(self._payload(upload["path"], audio_mode="none"))
            self.assertIn("rocm_dub_audio", {c["id"] for c in bad_audio["conflicts"]})
            self.assertFalse(bad_audio["readiness"]["ready"])
            rej = self._submit(self._payload(upload["path"], audio_mode="none"))
            self.assertEqual(rej.status_code, 400, rej.text)
            msg = rej.json().get("detail", "")
            self.assertIn("generate", str(msg))
            bad_cfg = self._preview(self._payload(upload["path"], cfg=2.0))
            self.assertIn("rocm_dub_cfg", {c["id"] for c in bad_cfg["conflicts"]})
            bad_extend = self._preview(self._payload(upload["path"], extend_clip=upload["path"]))
            self.assertIn("rocm_dub_unsupported", {c["id"] for c in bad_extend["conflicts"]})
            bad_lora = self._preview(self._payload(upload["path"], lora="some_lora.safetensors"))
            self.assertIn("rocm_dub_unsupported", {c["id"] for c in bad_lora["conflicts"]})
            bad_src = self._preview(self._payload(str(self.root / "missing.mp4")))
            self.assertIn("rocm_dub_source", {c["id"] for c in bad_src["conflicts"]})
            bad_size = self._preview(self._payload(upload["path"], aspect="custom", size="100x100"))
            self.assertIn("rocm_dub_size", {c["id"] for c in bad_size["conflicts"]})

            # Engine failure with a partial output must clean up the output file.
            with patch.dict(os.environ, {"FAKE_TELA_FAIL": "1"}):
                submit_fail = self._submit(self._payload(upload["path"], out_name="fail dub out.mp4"))
                self.assertEqual(submit_fail.status_code, 200, submit_fail.text)
                failed = self._wait_history("fail dub out.mp4")
                self.assertEqual(failed["status"], "failed", failed)
                self.assertIn("视频生成失败", failed.get("error", ""), failed)
            self.assertFalse((self.out_dir / "videos" / "fail dub out.mp4").exists())
            fail_cap = json.loads(self.capture.read_text(encoding="utf-8"))
            self.assertEqual(fail_cap["parsed"]["-o"], str(self.out_dir / "videos" / "fail dub out.mp4"))

            # Exit 0 output missing audio is rejected by Studio and archived output removed.
            with patch.dict(os.environ, {"FAKE_TELA_NO_AUDIO": "1"}):
                submit_noa = self._submit(self._payload(upload["path"], out_name="no audio out.mp4"))
                self.assertEqual(submit_noa.status_code, 200, submit_noa.text)
                noa = self._wait_history("no audio out.mp4")
                self.assertEqual(noa["status"], "failed", noa)
                self.assertIn("已清理不完整输出", noa.get("error", ""), noa)
            self.assertFalse((self.out_dir / "videos" / "no audio out.mp4").exists())

            # Capability gate: legacy engine without video_dub disables dub only.
            self._set_engine(video_dub=False)
            legacy = self._preview(self._payload(upload["path"]))
            self.assertIn("rocm_dub_capability", {c["id"] for c in legacy["conflicts"]})
            self.assertFalse(legacy["readiness"]["ready"])
            self.assertIn("video_dub", legacy["conflicts"][0]["message"])
            self.assertEqual(legacy["cmd_display"], "")
            rej_legacy = self._submit(self._payload(upload["path"]))
            self.assertEqual(rej_legacy.status_code, 400, rej_legacy.text)
            self.assertIn("video_dub", rej_legacy.text)

            # Capability gate: non-gfx1100 with video_dub=true is still rejected.
            self._set_engine(video_dub=True, arch="gfx1030")
            other = self._preview(self._payload(upload["path"]))
            self.assertIn("rocm_dub_device", {c["id"] for c in other["conflicts"]})
            msg = next(c["message"] for c in other["conflicts"] if c["id"] == "rocm_dub_device")
            self.assertIn("gfx1100", msg)
            self.assertIn("gfx1030", msg)
            self.assertFalse(other["readiness"]["ready"])

            # Truthfulness: Studio reports device validation status from the engine caps.
            self._set_engine(video_dub=True, validated=True)
            validated = self._preview(self._payload(upload["path"]))
            self.assertEqual(validated["conflicts"], [], validated)
            self.assertIs(validated["effective"]["video_dub_device_validated"], True)
            self.assertIn("设备已验证", validated["vram_plan"]["summary"])
            self.assertNotIn("尚未实机验证", validated["vram_plan"]["summary"])
        finally:
            if old_route is not None:
                old_route.app.directory = old_route_dir
                old_route.app.all_directories = old_route_dirs
            stack.close()


if __name__ == "__main__":
    unittest.main()
