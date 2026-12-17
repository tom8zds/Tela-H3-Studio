"""Offline isolated Studio flow for ROCm Video Extend (`render --extend`).

Real FastAPI app + queue + worker + HTTP routes on 127.0.0.1, real FFmpeg/ffprobe
with synthetic soundful/silent prefixes, and a simulated tela executable that
enforces the Rust c018bcb `render --extend` flag/modifier whitelist and writes a
real N-frame delivery MP4. No model, GPU, network, user configuration or real
inference is used.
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
from tests.test_rocm_video_extend import VE, validate_rocm_extend_argv

FAKE_TELA = r'''#!/usr/bin/env python3
import json, os, re, subprocess, sys
from pathlib import Path

argv = sys.argv
args = argv[1:]
if args[:1] == ["--version"]:
    print("tela 0.5.3-rocm")
    raise SystemExit(0)
if args[:1] == ["render"] and "--help" in args:
    print("fake tela render help")
    raise SystemExit(0)
if args[:1] == ["doctor"]:
    arch = os.environ.get("FAKE_TELA_GPU_ARCH", "gfx1100")
    caps = {
        "video": True, "text_to_video": True, "video_audio": True,
        "video_attention": ["bf16", "bf16-wmma", "ck-int8-tiled", "ck-sol-tiled"] if arch == "gfx1100" else ["bf16"],
        "video_vae_attention": ["original", "ck-int8"] if arch == "gfx1100" else ["original"],
        "inpaint": False, "dit_quant": ["w4a8", "int8"], "upscale": False,
    }
    ve = os.environ.get("FAKE_TELA_VE_JSON", "")
    if ve:
        caps["video_extend"] = json.loads(ve)
    print(json.dumps({
        "backend": "rocm",
        "gpu": {"name": "Simulated Radeon " + arch, "arch": arch, "device": 0,
                "vram_total_mb": 16384, "vram_free_mb": 15000,
                "driver_version": 0, "runtime_version": 0, "support": "native"},
        "gpus": [{"device": 0, "name": "Simulated Radeon " + arch, "arch": arch,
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
args = args[1:]

EXT_ALLOWED = {"--models", "--checkpoint", "--text-encoder", "--video-vae", "--audio-vae",
    "--tokenizer",
    "--size", "--frames", "--audio", "--sampler", "--steps", "--shift", "--cfg",
    "--seed", "--crf", "--pix-fmt", "--ffmpeg", "--ffprobe", "--prompt",
    "--prompt-neg", "--quant", "--extend", "--preview", "--vram-budget",
    "--ram-budget", "--device", "-o"}
EXT_FORBIDDEN = {"--dub", "--first-frame", "--last-frame", "--ref", "--lora", "--video-preset",
    "--step-cache", "--step-cache-thresh", "--step-cache-alpha", "--knots",
    "--canvas", "--mask", "--upscaler", "--latent-upscaler", "--spark",
    "--window-frames", "--cuda-graph"}
EXTS = ("mp4", "mov", "mkv", "webm", "avi")

def fail(msg):
    print("fake tela: " + msg, file=sys.stderr)
    raise SystemExit(2)

def video_ext(path):
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    return "." in name and name.rsplit(".", 1)[-1].lower() in EXTS

def parse_extend(raw):
    if not raw:
        fail("missing --extend path")
    path, frames, at, no_audio, soft = raw, None, None, False, False
    while ":" in path:
        head, tail = path.rsplit(":", 1)
        if tail == "soft":
            if soft: fail("duplicate --extend :soft")
            soft = True; path = head
        elif tail == "no-audio":
            if no_audio: fail("duplicate --extend :no-audio")
            no_audio = True; path = head
        elif tail.startswith("at="):
            if at is not None: fail("duplicate --extend :at")
            v = tail[3:]
            if not re.fullmatch(r"-?[0-9]+", v): fail("invalid --extend :at=<idx> value %r" % v)
            at = int(v); path = head
        elif re.fullmatch(r"[0-9]+", tail):
            if frames is not None: fail("duplicate --extend frame count")
            frames = int(tail); path = head
        elif re.fullmatch(r"-[0-9]+", tail):
            fail("--extend anchor frame count must be non-negative")
        elif tail == "":
            fail("empty --extend modifier after ':'")
        elif video_ext(head):
            fail("unsupported --extend modifier :" + tail)
        else:
            break
    path = path.strip()
    if not path: fail("empty --extend path")
    if soft: fail("--extend :soft is not supported")
    return path, frames or 0, at, no_audio

if "--extend" not in args:
    fail("fake tela only implements render --extend")
pairs = {}
i = 0
while i < len(args):
    key = args[i]
    if key not in EXT_ALLOWED: fail("unsupported H3 video option " + key)
    if i + 1 >= len(args): fail("missing value for " + key)
    val = args[i + 1]
    if val.startswith("--"): fail("missing value for " + key)
    if key in EXT_FORBIDDEN: fail(key + " is not allowed with --extend")
    if key != "--quant" and key in pairs: fail("duplicate " + key)
    pairs[key] = val
    i += 2
for req_flag in ("--checkpoint", "--text-encoder", "--video-vae", "--size", "--frames", "--audio",
                 "--sampler", "--steps", "--shift", "--cfg", "--seed", "--crf", "--pix-fmt",
                 "--ffmpeg", "--ffprobe", "--prompt", "--extend", "-o"):
    if req_flag not in pairs: fail("missing required " + req_flag)
if pairs["--audio"] not in ("generate", "none"): fail("--audio expects generate or none")
if pairs["--audio"] == "generate" and "--audio-vae" not in pairs: fail("missing --audio-vae")
if pairs["--sampler"] != "euler": fail("use Euler for extend")
m = re.fullmatch(r"([0-9]+)x([0-9]+)", pairs["--size"])
if not m: fail("use --size WIDTHxHEIGHT")
w, h = int(m.group(1)), int(m.group(2))
if not (64 <= w <= 4096 and 64 <= h <= 4096 and w % 32 == 0 and h % 32 == 0):
    fail("extend size must be 32-multiple within 64..4096")
if not re.fullmatch(r"[0-9]+", pairs["--frames"]): fail("invalid --frames")
frames = int(pairs["--frames"])
if frames < 2: fail("--extend needs at least 2 delivered frames")
prefix, k_frames, at, no_audio = parse_extend(pairs["--extend"])
if at is None: at = 0
if not (-frames <= at <= frames): fail("--extend :at must be in [%d, %d]" % (-frames, frames))
ppath = Path(prefix)
if not ppath.is_file(): fail("--extend prefix file not found: " + prefix)
if ppath.suffix.lower().lstrip(".") not in EXTS: fail("--extend expects a local MP4/MOV/MKV/WebM/AVI clip")
ffprobe, ffmpeg = pairs["--ffprobe"], pairs["--ffmpeg"]
def probe_media(path):
    r = subprocess.run([ffprobe, "-v", "error", "-print_format", "json", "-show_streams",
                        "-show_format", str(path)], capture_output=True, text=True)
    if r.returncode != 0: fail("ffprobe failed")
    return json.loads(r.stdout or "{}")
info = probe_media(ppath)
streams = info.get("streams") or []
vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
if vstream is None: fail("missing video stream")
rate = vstream.get("r_frame_rate", "24/1")
nb = int(vstream.get("nb_frames") or 0)
if nb > 0 and rate in ("24/1", "24/1.0", "24"):
    prefix_frames = nb
else:
    dur = float(vstream.get("duration") or (info.get("format") or {}).get("duration") or 0)
    prefix_frames = int(round(dur * 24))
if prefix_frames < 5: fail("--extend needs at least five continuous prefix frames")
grid = 5 + 17 * ((frames - 5 + 16) // 17) if frames > 5 else 5
if k_frames == 0:
    avail = min(prefix_frames, grid)
    if avail < 5: fail("cannot select five context frames")
    context_frames = 5 + (avail - 5) // 17 * 17
else:
    if k_frames < 5: fail("anchor frames must be 0 or at least 5")
    if k_frames > prefix_frames: fail("anchor frames exceed prefix")
    context_frames = k_frames
audio_generate = pairs["--audio"] == "generate"
audio_context = audio_generate and not no_audio
samples_until = lambda f: (f * 32000 + 12) // 24
if audio_context:
    if astream is None: fail("--extend needs an audio stream in the prefix; pass :no-audio or --audio none")
    def stime(s):
        try:
            v = float(s.get("start_time"))
            return v
        except (TypeError, ValueError):
            return None
    vs, as_ = stime(vstream), stime(astream)
    if vs is None or as_ is None: fail("missing extend prefix audio/video timestamps")
    if abs(vs - as_) > 0.001: fail("extend requires synchronized prefix audio (video/audio start offset <= 1 ms)")
    if astream.get("channels") not in (1, 2): fail("extend requires mono or stereo prefix audio")
    arate = int(astream.get("sample_rate") or 0)
    if not (0 < arate <= 1000000): fail("invalid prefix audio sample rate")
    adur = float(astream.get("duration") or (info.get("format") or {}).get("duration") or 0)
    if adur > 0 and adur + 0.005 < prefix_frames / 24.0:
        fail("prefix audio is too short")
    steps = (samples_until(prefix_frames) - samples_until(prefix_frames - context_frames)) // 800
    if steps <= 0: fail("--extend audio context needs at least 800 stereo samples")
out = Path(pairs["-o"])
if out.suffix.lower() != ".mp4": fail("expected .mp4 output")
if out.exists(): fail("video output already exists")
out.parent.mkdir(parents=True, exist_ok=True)
capture = os.environ.get("FAKE_TELA_CAPTURE", "")
if capture:
    path = Path(capture)
    existing = []
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            existing = []
    existing.append({
        "argv": argv, "parsed": pairs, "extend": {
            "path": prefix, "frames": k_frames, "at": at, "no_audio": no_audio,
            "prefix_frames": prefix_frames, "context_frames": context_frames,
            "delivery_frames": frames, "sampling_frames": grid, "audio_context": audio_context,
        },
        "output": str(out),
    })
    path.write_text(json.dumps(existing, ensure_ascii=False), encoding="utf-8")
if os.environ.get("FAKE_TELA_FAIL") == "partial":
    out.write_bytes(b"partial-mp4-from-interrupted-render")
    print("fake tela: simulated extend failure", file=sys.stderr)
    raise SystemExit(3)
dur = frames / 24.0
cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
       "-f", "lavfi", "-i", "testsrc=size=%dx%d:rate=24:duration=%.6f" % (w, h, dur)]
if audio_generate:
    cmd += ["-f", "lavfi", "-i", "sine=frequency=330:sample_rate=32000:duration=%.6f" % dur]
cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-frames:v", str(frames)]
if audio_generate:
    cmd += ["-c:a", "aac", "-ar", "32000", "-ac", "2", "-t", "%.6f" % dur]
else:
    cmd += ["-an"]
cmd += [str(out)]
r = subprocess.run(cmd, capture_output=True, text=True)
if r.returncode != 0:
    fail("output encoding failed: " + r.stderr)
print("H3 EXTEND known_prefix=%d context=%d delivery=%d sampling_frames=%d audio_context=%s" % (
    prefix_frames, context_frames, frames, grid, str(audio_context).lower()))
raise SystemExit(0)
'''


class RocmVideoExtendOfflineTests(unittest.TestCase):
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
        self._tmp = tempfile.TemporaryDirectory(prefix="rocm extend offline-")
        self.root = Path(self._tmp.name)
        self.bin_dir = self.root / "bin with space"
        self.out_dir = self.root / "outputs"
        for sub in ("uploads", "videos", "images", "swaps", "upscales", "cache"):
            (self.out_dir / sub).mkdir(parents=True, exist_ok=True)
        self.bin_dir.mkdir(parents=True)
        tela = self.bin_dir / "tela"
        tela.write_text(FAKE_TELA, encoding="utf-8")
        tela.chmod(tela.stat().st_mode | stat.S_IXUSR)
        for name, target in (("ffmpeg", self.ffmpeg), ("ffprobe", self.ffprobe)):
            (self.bin_dir / name).symlink_to(target)
        self.models_dir = self.root / "models with space"
        self.tok_dir = self.models_dir / "text_encoders" / "qwen25_tokenizer"
        self.tok_dir.mkdir(parents=True)
        (self.tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
        (self.tok_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        self.cfg_file = self.root / "studio_config.json"
        self.cfg_file.write_text(json.dumps({
            "models_dir": str(self.models_dir), "comfyui_fallback": False, "gpu_device": 0,
            "auto_check_update": False, "llm_auto_analyze": False, "ram_budget_mode": "off",
        }), encoding="utf-8")
        self.capture = self.root / "tela_capture.json"
        self.sources = self.root / "sources with space"
        self.sources.mkdir()
        self.sound = self.sources / "landscape clip with space.mp4"
        self.silent = self.sources / "silent clip.mp4"
        self.colon = self.sources / "前续 clip:take 1.mp4"
        self._make_clip(self.sound, audio_dur=2.0)
        self._make_clip(self.silent, audio_dur=0.0)
        shutil.copyfile(self.sound, self.colon)
        self.server = None

    def tearDown(self):
        if self.server is not None:
            self.server.should_exit = True
            if getattr(self, "_thread", None):
                self._thread.join(timeout=5)
        self._tmp.cleanup()

    def _make_clip(self, path, *, audio_dur):
        cmd = [self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
               "-f", "lavfi", "-i", "testsrc=size=320x180:rate=24:duration=2.0"]
        if audio_dur > 0:
            cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={audio_dur}"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
        if audio_dur > 0:
            cmd += ["-c:a", "aac"]
        cmd += ["-t", "2.0", str(path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        meta = self._probe(path)
        self.assertEqual((meta["width"], meta["height"], meta["frames"]), (320, 180, 48), meta)
        self.assertEqual(meta["has_audio"], audio_dur > 0, meta)

    def _probe(self, path):
        out = subprocess.run([self.ffprobe, "-v", "error", "-print_format", "json",
                              "-show_streams", "-show_format", str(path)],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        data = json.loads(out.stdout or "{}")
        streams = data.get("streams", [])
        v = next((s for s in streams if s.get("codec_type") == "video"), {})
        a = next((s for s in streams if s.get("codec_type") == "audio"), {})
        return {"width": int(v.get("width") or 0), "height": int(v.get("height") or 0),
                "frames": int(v.get("nb_frames") or 0), "has_audio": bool(a),
                "codec": v.get("codec_name", ""), "fps": v.get("r_frame_rate", ""),
                "audio_rate": int(a.get("sample_rate") or 0) if a else 0,
                "audio_channels": int(a.get("channels") or 0) if a else 0,
                "duration": float((data.get("format") or {}).get("duration") or 0)}

    def _fake_scan(self, models_path=None, gpu_cc=0, extra_roots=None, tela_version="", **_kw):
        return copy.deepcopy({
            "available_dit": [
                {"filename": "minimax-h3-fl2va-int4.safetensors", "abs_path": str(self.models_dir / "fl2va.safetensors"),
                 "role": "fl2va", "precision": "int4", "rocm_video_int4": True, "compatible": True},
                {"filename": "minimax-h3-ref2va-int4.safetensors", "role": "ref2va", "precision": "int4",
                 "rocm_video_int4": True, "compatible": True},
            ],
            "available_text_encoders": [
                {"filename": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "precision": "int8", "size_gb": 27.1},
            ],
            "catalog": [
                {"id": "video_vae_int8", "installed": True,
                 "abs_path": str(self.models_dir / "video_vae_int8.safetensors")},
                {"id": "audio_vae_fp32", "installed": True,
                 "abs_path": str(self.models_dir / "audio_vae_fp32.safetensors")},
            ],
            "available_loras": [], "available_image_vaes": [], "available_upscalers": [],
            "available_upscaler_vaes": [], "available_latent_upscalers": [], "available_controlnets": [],
            "available_dials": [], "available_refmods": [], "available_dwd_adapters": [],
            "incompatible_dit": [], "has_h3_image_dit": False,
            "has_viggle_remake_swap": False, "has_viggle_remake_edit": False,
            "ready_for_image": False, "ready_for_video": True, "ready_for_swap": False,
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
            "FAKE_TELA_VE_JSON": json.dumps(VE),
            "FAKE_TELA_GPU_ARCH": "gfx1100",
        }, clear=False))
        os.environ.pop("FAKE_TELA_FAIL", None)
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
        return data

    def _captures(self):
        if not self.capture.is_file():
            return []
        return json.loads(self.capture.read_text(encoding="utf-8"))

    def _payload(self, clip_path, **overrides):
        body = {
            "video_submode": "extend", "prompt": "继续这只猫走向窗边",
            "aspect": "custom", "size": "256x256", "seconds": 1, "seed": 42,
            "extend_clip": clip_path, "extend_frames": 22, "extend_at": -3,
            "extend_no_audio": False, "extend_soft": False,
            "audio_mode": "generate", "lora": "none", "lora_mode": "auto", "lora_strength": 1,
            "step_cache": "off", "step_cache_thresh": None,
            "checkpoint": "auto", "text_encoder": "", "dit_quant": "auto", "vae_dec_quant": "auto",
            "cuda_graph": "off", "sampler": "euler", "steps": 0, "cfg": 1.0, "shift": "6/3",
            "knots": "", "spark_mode": "off", "window_mode": "off", "prompt_neg": "",
            "crf": 18, "pix_fmt": "yuv420p", "out_name": "", "batch_count": 1,
            "batch_seed_mode": "random", "extra_args": "", "rocm_video_preset": "",
            "rocm_lightx_sol": False, "rocm_lora_wmma": False, "rocm_vae_ck": False,
        }
        body.update(overrides)
        return body

    def _preview(self, payload):
        resp = self.session.post(
            self.base + "/api/preview-cmd",
            json={"task": "video", "mode": "pro", "fresh": True, "params": payload},
            timeout=15,
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    def _submit(self, payload):
        return self.session.post(self.base + "/api/generate/video", json=payload, timeout=15)

    def _wait_history(self, item_re, *, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            hist = self.session.get(self.base + "/api/history?kind=video", timeout=5).json()
            items = [it for it in hist["items"] if it.get("status") in ("done", "failed", "canceled")]
            for it in items:
                if item_re is None or item_re(it):
                    return it
            time.sleep(0.15)
        hist = self.session.get(self.base + "/api/history?kind=video", timeout=5).json()
        task = self.session.get(self.base + "/api/task", timeout=5).json()
        self.fail(f"queue task did not finish: hist={hist.get('items')} task={ {k: task.get(k) for k in ('running','title','last_error')} }")

    def test_http_preview_queue_delivery_and_rejections(self):
        stack = ExitStack()
        old_route = old_route_dir = old_route_dirs = None
        try:
            old_route, old_route_dir, old_route_dirs = self._enter_isolated(stack)
            status = self._start()
            env = status["env"]
            self.assertEqual(env["doctor"]["backend"], "rocm")
            self.assertEqual(env["doctor"]["gpu_arch"], "gfx1100")
            cap = env["doctor"]["capabilities"]["video_extend"]
            self.assertEqual(cap, VE)
            self.assertFalse(cap["device_validated"])
            self.assertFalse(cap["default_enabled"])
            self.assertTrue(status["models"]["ready_for_video"])

            # Same standard entrypoint as the UI: upload -> preview-cmd -> generate/video.
            up = self._upload(self.sound)
            preview = self._preview(self._payload(
                up["path"], out_name="extend out 中文.mp4", extend_no_audio=False))
            self.assertEqual(preview["conflicts"], [], preview)
            self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
            import shlex
            display_argv = shlex.split(preview["cmd_display"])
            flags = validate_rocm_extend_argv(display_argv)
            self.assertEqual(flags["--extend"], f"{up['path']}:22:at=-3")
            self.assertEqual(flags["--frames"], "24")
            self.assertEqual(flags["--size"], "256x256")
            self.assertEqual(flags["--audio"], "generate")
            self.assertEqual(flags["--sampler"], "euler")
            self.assertEqual(flags["--steps"], "25")
            self.assertEqual(flags["--shift"], "6/3")
            self.assertEqual(flags["--cfg"], "1")
            self.assertEqual(flags["--seed"], "42")
            self.assertEqual(flags["--crf"], "18")
            self.assertEqual(flags["--prompt"], "@prompt.txt")
            self.assertEqual(flags["--tokenizer"], str(self.tok_dir))
            self.assertIn(" ", flags["--tokenizer"])
            for forbidden in ("--dub", "--first-frame", "--last-frame", "--ref", "--lora",
                              "--video-preset", "--step-cache", "--knots"):
                self.assertNotIn(forbidden, preview["cmd_display"])
            self.assertIn("实机未验证", preview["vram_plan"]["summary"])

            submit = self._submit(self._payload(
                up["path"], out_name="extend out 中文.mp4", extend_no_audio=False))
            self.assertEqual(submit.status_code, 200, submit.text)
            self.assertTrue(submit.json()["ok"])
            item = self._wait_history(lambda it: it.get("status") == "done")
            self.assertEqual(item["status"], "done", item)
            self.assertIn("视频无缝续写 (ROCm · 24 帧", item["title"])
            result = item["result"]
            self.assertEqual(result["kind"], "video")
            self.assertEqual(result["name"], "extend out 中文.mp4")
            self.assertEqual(result["seed"], 42)
            out_file = Path(result["path"])
            self.assertTrue(out_file.is_file())
            self.assertTrue(out_file.resolve().is_relative_to((self.out_dir / "videos").resolve()))
            served = self.session.get(self.base + result["url"], timeout=10)
            self.assertEqual(served.status_code, 200)
            self.assertGreater(len(served.content), 1000)
            meta_probe = self._probe(out_file)
            # Delivery is only the newly sampled N=24 frames, never prefix + delivery.
            self.assertEqual(meta_probe["frames"], 24)
            self.assertEqual((meta_probe["width"], meta_probe["height"]), (256, 256))
            self.assertEqual(meta_probe["codec"], "h264")
            self.assertEqual(meta_probe["fps"], "24/1")
            self.assertTrue(meta_probe["has_audio"])
            self.assertEqual((meta_probe["audio_rate"], meta_probe["audio_channels"]), (32000, 2))

            meta = json.loads(out_file.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["kind"], "video")
            self.assertEqual(meta["frames"], 24)
            self.assertEqual(meta["seconds"], 1.0)
            self.assertEqual(meta["rocm_workflow"], "EXTEND")
            self.assertEqual(meta["padded_frames"], 39)
            self.assertEqual(meta["audio_mode"], "generate")
            self.assertEqual(meta["params"]["extend_clip"], up["path"])
            self.assertEqual(meta["params"]["extend_frames"], 22)
            self.assertEqual(meta["params"]["extend_at"], -3)
            ext = meta["extend"]
            self.assertEqual(ext["path"], up["path"])
            self.assertEqual(ext["spec"], f"{up['path']}:22:at=-3")
            self.assertEqual(ext["known_prefix_frames"], 48)
            self.assertEqual(ext["known_prefix_source_range"], [0, 48])
            self.assertEqual(ext["context_frames"], 22)
            self.assertEqual(ext["context_source_range"], [26, 48])
            self.assertEqual(ext["context_timeline_range"], [-1, 21])
            self.assertEqual(ext["context_end"], 21)
            self.assertEqual(ext["delivery_frames"], 24)
            self.assertEqual(ext["delivery_source_range"], [48, 72])
            self.assertEqual(ext["sampling_frames"], 39)
            self.assertEqual(ext["target_size"], [256, 256])
            self.assertTrue(ext["audio_context"])
            self.assertFalse(ext["no_audio"])
            self.assertFalse(ext["device_validated"])
            self.assertFalse(ext["default_enabled"])
            self.assertEqual(ext["soft_supported"], False)

            # The simulated engine received the exact contract argv and the real uploaded clip.
            caps = self._captures()
            self.assertEqual(len(caps), 1)
            cap0 = caps[0]
            self.assertEqual(cap0["parsed"]["--extend"], f"{up['path']}:22:at=-3")
            self.assertEqual(cap0["parsed"]["--tokenizer"], str(self.tok_dir))
            self.assertEqual(cap0["extend"]["prefix_frames"], 48)
            self.assertEqual(cap0["extend"]["context_frames"], 22)
            self.assertEqual(cap0["extend"]["delivery_frames"], 24)
            self.assertEqual(cap0["extend"]["sampling_frames"], 39)
            self.assertTrue(cap0["extend"]["audio_context"])

            # Auto context (no :frames / :at / :no-audio) with a colon+space+Unicode path.
            auto = self._preview(self._payload(
                str(self.colon), extend_frames=0, extend_at=None, extend_no_audio=False))
            self.assertEqual(auto["conflicts"], [], auto)
            auto_flags = validate_rocm_extend_argv(shlex.split(auto["cmd_display"]))
            self.assertEqual(auto_flags["--extend"], str(self.colon))
            self.assertEqual(auto["effective"]["extend"]["context_frames"], 39)
            self.assertTrue(auto["effective"]["extend"]["audio_context"])

            # Silent prefix requires :no-audio or --audio none; :no-audio still generates audio.
            silent_reject = self._preview(self._payload(str(self.silent), extend_no_audio=False))
            self.assertFalse(silent_reject["readiness"]["ready"])
            self.assertIn("rocm_video_extend_audio_missing",
                          [c["id"] for c in silent_reject["conflicts"]])
            self.assertIn(":no-audio", silent_reject["conflicts"][0]["message"])
            bad_submit = self._submit(self._payload(str(self.silent), extend_no_audio=False))
            self.assertEqual(bad_submit.status_code, 400)
            self.assertIn(":no-audio", bad_submit.json()["detail"])
            self.assertEqual(len(self._captures()), 1)

            silent_ok = self._preview(self._payload(str(self.silent), extend_no_audio=True,
                                                    extend_frames=0, extend_at=None))
            self.assertEqual(silent_ok["conflicts"], [], silent_ok)
            self.assertFalse(silent_ok["effective"]["extend"]["audio_context"])
            submit2 = self._submit(self._payload(str(self.silent), extend_no_audio=True,
                                                 extend_frames=0, extend_at=None,
                                                 out_name="silent extend.mp4"))
            self.assertEqual(submit2.status_code, 200, submit2.text)
            item2 = self._wait_history(lambda it: it.get("result", {}).get("name") == "silent extend.mp4")
            self.assertEqual(item2["status"], "done", item2)
            probe2 = self._probe(Path(item2["result"]["path"]))
            self.assertEqual(probe2["frames"], 24)
            self.assertTrue(probe2["has_audio"])
            cap1 = self._captures()[-1]
            self.assertEqual(cap1["parsed"]["--extend"], f"{self.silent}:no-audio")
            self.assertEqual(cap1["parsed"]["--audio"], "generate")
            self.assertEqual(cap1["extend"]["context_frames"], 39)
            self.assertFalse(cap1["extend"]["audio_context"])

            # --audio none delivers a silent clip and drops --audio-vae / prefix audio context.
            none_preview = self._preview(self._payload(str(self.sound), audio_mode="none",
                                                      extend_no_audio=False, extend_frames=0, extend_at=None))
            self.assertEqual(none_preview["conflicts"], [], none_preview)
            none_flags = validate_rocm_extend_argv(shlex.split(none_preview["cmd_display"]))
            self.assertEqual(none_flags["--audio"], "none")
            self.assertNotIn("--audio-vae", none_flags)
            self.assertFalse(none_preview["effective"]["extend"]["audio_context"])
            submit3 = self._submit(self._payload(str(self.sound), audio_mode="none",
                                                 extend_no_audio=False, extend_frames=0,
                                                 extend_at=None, out_name="mute extend.mp4"))
            self.assertEqual(submit3.status_code, 200, submit3.text)
            item3 = self._wait_history(lambda it: it.get("result", {}).get("name") == "mute extend.mp4")
            self.assertEqual(item3["status"], "done", item3)
            probe3 = self._probe(Path(item3["result"]["path"]))
            self.assertEqual(probe3["frames"], 24)
            self.assertFalse(probe3["has_audio"])
            cap2 = self._captures()[-1]
            self.assertEqual(cap2["parsed"]["--audio"], "none")
            self.assertNotIn("--audio-vae", cap2["parsed"])

            # Context/anchor, :at, :soft and mutex boundaries are readable rejections with no run.
            for kw, cid, needle in (
                (dict(extend_frames=4), "rocm_video_extend_frames", "锚定帧数"),
                (dict(extend_frames=49), "rocm_video_extend_frames", "锚定帧数"),
                (dict(extend_at=25), "rocm_video_extend_at", "[-N, N]"),
                (dict(extend_at=-25), "rocm_video_extend_at", "[-N, N]"),
                (dict(extend_soft=True), "rocm_video_extend_soft", ":soft"),
                (dict(lora="turbo.safetensors"), "rocm_video_extend_lora_mutex", "--lora"),
                (dict(step_cache="tea", step_cache_thresh=0.15), "rocm_video_extend_step_cache_mutex", "--step-cache"),
                (dict(rocm_video_preset="czx15"), "rocm_video_extend_preset_mutex", "--video-preset"),
                (dict(first_frame="a.png"), "rocm_video_extend_input_mutex", "--ref"),
                (dict(canvas_path=str(self.sound)), "rocm_video_extend_inpaint_mutex", "--canvas"),
                (dict(dub_video=str(self.sound)), "rocm_video_extend_dub_mutex", "--dub"),
                (dict(audio_mode="forced"), "rocm_video_extend_audio", "forced"),
                (dict(size="100x100"), "rocm_video_extend_size", "32 的倍数"),
                (dict(extra_args="--foo bar"), "rocm_video_extra", "表单参数"),
            ):
                payload = self._payload(str(self.sound))
                payload.update(kw)
                p = self._preview(payload)
                self.assertFalse(p["readiness"]["ready"], kw)
                self.assertIn(cid, [c["id"] for c in p["conflicts"]], (kw, p["conflicts"]))
                messages = " ".join(c["message"] for c in p["conflicts"])
                self.assertIn(needle, messages, (kw, messages))
                r = self._submit(payload)
                self.assertEqual(r.status_code, 400, (kw, r.text))
                self.assertIn(needle, r.json()["detail"], (kw, r.json()))
            # Boundary values that must stay accepted.
            for kw in (dict(extend_frames=5), dict(extend_frames=48), dict(extend_frames=0, extend_at=None),
                       dict(extend_at=24), dict(extend_at=-24)):
                p = self._preview(self._payload(str(self.sound), **kw))
                self.assertEqual(p["conflicts"], [], (kw, p["conflicts"]))
                self.assertTrue(p["readiness"]["ready"], kw)
            self.assertEqual(len(self._captures()), 3)

            # Failure cleanup: a partial output from an interrupted engine run is removed.
            os.environ["FAKE_TELA_FAIL"] = "partial"
            fail_submit = self._submit(self._payload(str(self.sound), out_name="failed extend.mp4",
                                                    extend_no_audio=True))
            self.assertEqual(fail_submit.status_code, 200, fail_submit.text)
            failed = self._wait_history(lambda it: it.get("status") == "failed")
            self.assertEqual(failed["status"], "failed", failed)
            self.assertIn("视频生成失败", failed.get("error", ""))
            os.environ.pop("FAKE_TELA_FAIL", None)
            self.assertFalse((self.out_dir / "videos" / "failed extend.mp4").exists())
            self.assertFalse((self.out_dir / "videos" / "failed extend.meta.json").exists())
            self.assertEqual(list((self.out_dir / "videos").glob("failed extend*")), [])
            # No stray staged file survives either.
            self.assertEqual(list((self.out_dir / "cache").glob("stage_*")), [])

            # Old engines without capabilities.video_extend reject with a readable hint; the
            # ordinary ROCm video route stays intact without the capability.
            os.environ["FAKE_TELA_VE_JSON"] = ""
            old_preview = self._preview(self._payload(str(self.sound)))
            self.assertFalse(old_preview["readiness"]["ready"])
            self.assertIn("rocm_video_extend_capability",
                          [c["id"] for c in old_preview["conflicts"]])
            self.assertIn("capabilities.video_extend", old_preview["conflicts"][0]["message"])
            old_submit = self._submit(self._payload(str(self.sound)))
            self.assertEqual(old_submit.status_code, 400)
            self.assertIn("capabilities.video_extend", old_submit.json()["detail"])
            std_payload = {
                "video_submode": "standard", "prompt": "一只猫", "aspect": "custom",
                "size": "256x256", "seconds": 1, "seed": 1, "audio_mode": "generate",
                "lora": "none", "step_cache": "off", "checkpoint": "auto",
                "sampler": "euler", "dit_quant": "auto", "vae_dec_quant": "auto", "cuda_graph": "off",
            }
            std_old = self._preview(std_payload)
            self.assertEqual(std_old["conflicts"], [], std_old)
            self.assertTrue(std_old["readiness"]["ready"], std_old["readiness"])
            self.assertNotIn("--extend", std_old["cmd_display"])

            # Non-gfx1100 engines keep the contract object but disable extend with a device reason.
            os.environ["FAKE_TELA_VE_JSON"] = json.dumps(VE)
            os.environ["FAKE_TELA_GPU_ARCH"] = "gfx1030"
            gfx_preview = self._preview(self._payload(str(self.sound)))
            self.assertFalse(gfx_preview["readiness"]["ready"])
            self.assertIn("gfx1100", gfx_preview["conflicts"][0]["message"])
            self.assertEqual(len(self._captures()), 4)  # only the partial-failure attempt ran
        finally:
            if old_route is not None:
                old_route.app.directory = old_route_dir
                old_route.app.all_directories = old_route_dirs
            stack.close()


if __name__ == "__main__":
    unittest.main()
