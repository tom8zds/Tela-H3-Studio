"""Offline isolated Studio flow for ROCm Video Inpaint.

Real FastAPI app + queue + worker + HTTP routes on 127.0.0.1, real FFmpeg/ffprobe
with synthetic clips, and a simulated tela executable that enforces the engine's
strict `video_inpaint::parse` whitelist. No model, GPU, network, user config or
real inference is used.
"""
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

def fail(msg, code=2):
    print("fake tela:", msg, file=sys.stderr)
    raise SystemExit(code)

argv = sys.argv
args = argv[1:]
if args[:1] == ["--version"]:
    print("tela 0.1.0-rocm")
    raise SystemExit(0)
if args[:1] == ["render"] and "--help" in args:
    print("fake tela render help")
    raise SystemExit(0)
if args[:1] == ["doctor"]:
    caps = {
        "inpaint": True, "dit_quant": ["w4a8", "int8"], "upscale": False,
        "video": True, "text_to_video": True, "video_audio": True,
        "video_inpaint": True, "video_inpaint_device_validated": False,
        "video_inpaint_mask_formats": ["png", "jpg", "jpeg", "webp", "video"],
        "video_inpaint_diff_diffusion": ["auto", "off"],
        "video_inpaint_audio": ["auto", "canvas", "forced", "generate", "none"],
        "video_inpaint_per_row_timestep": False,
        "video_attention": ["bf16", "bf16-wmma", "ck-int8-tiled", "ck-sol-tiled"],
        "video_preview": True,
    }
    caps.update(json.loads(os.environ.get("FAKE_TELA_CAPS_JSON", "{}")))
    arch = os.environ.get("FAKE_TELA_ARCH", "gfx1100")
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
    fail("unsupported args " + repr(args))
args = args[1:]

def probe(path, ffprobe):
    p = subprocess.run([
        ffprobe, "-v", "error", "-print_format", "json", "-show_format",
        "-show_streams", str(path),
    ], capture_output=True, text=True)
    if p.returncode != 0:
        fail("ffprobe failed: " + p.stderr)
    return json.loads(p.stdout or "{}")

ALLOWED = {
    "--canvas", "--mask", "--denoise", "--diff-diffusion", "--audio", "--frames",
    "--size", "--sampler", "--lora", "--step-cache", "--step-cache-thresh",
    "--step-cache-alpha", "--video-preset", "--knots", "--first-frame",
    "--last-frame", "--ref", "--facefix", "--pix-fmt", "--preview", "--audio-vae",
    "--crf", "--models", "--device", "--prompt", "--prompt-neg", "--text-encoder",
    "--tokenizer", "--video-vae", "--checkpoint", "--seed", "--steps", "--cfg",
    "--vram-budget", "--ram-budget", "--shift", "--ffmpeg", "--ffprobe",
    "--preview-dir",
}
PAIR_ONLY = {
    "--canvas", "--mask", "--denoise", "--diff-diffusion", "--audio", "--frames",
    "--size", "--sampler", "--lora", "--step-cache", "--step-cache-thresh",
    "--step-cache-alpha", "--video-preset", "--knots", "--first-frame",
    "--last-frame", "--ref", "--facefix", "--pix-fmt", "--preview", "--audio-vae",
    "--crf", "--models", "--device", "--prompt", "--prompt-neg", "--text-encoder",
    "--tokenizer", "--video-vae", "--checkpoint", "--seed", "--steps", "--cfg",
    "--vram-budget", "--ram-budget", "--shift", "--ffmpeg", "--ffprobe",
    "--preview-dir",
}
if len(args) % 2 != 0:
    # Mirror the engine parser: bare --facefix expands to "--facefix on".
    if "--facefix" not in args:
        fail("odd argument count")
expanded = []
i = 0
while i < len(args):
    if args[i] == "--facefix":
        nxt = args[i + 1] if i + 1 < len(args) else None
        if nxt is not None and not nxt.startswith("-"):
            expanded += ["--facefix", nxt]
            i += 2
        else:
            expanded += ["--facefix", "on"]
            i += 1
    else:
        if i + 1 >= len(args):
            fail("missing value for " + args[i])
        expanded += [args[i], args[i + 1]]
        i += 2
seen = set()
vals = {}
quant_attn = None
out = None
for i in range(0, len(expanded), 2):
    key, val = expanded[i], expanded[i + 1]
    if not key.startswith("-"):
        fail("enexpected argument " + key)
    if val.startswith("--"):
        fail("missing value for " + key)
    if key in ("-o", "--output", "--out"):
        if out is not None:
            fail("duplicate output path")
        out = val
        continue
    if key != "--quant" and key in seen:
        fail("duplicate " + key)
    seen.add(key)
    if key == "--quant":
        if val.startswith("attn="):
            mode = val.split("=", 1)[1]
            if mode not in ("bf16", "bf16-wmma", "int8", "ck-int8", "ck-int8-tiled", "ck-sol", "ck-sol-tiled"):
                fail("unsupported video attention " + val)
            if quant_attn is not None:
                fail("duplicate video attention option")
            quant_attn = mode
        elif val in ("dit=w4a8", "dit=auto", "text=int8", "vae-video-dec=int8"):
            pass
        else:
            fail("unsupported quant " + val)
        continue
    if key not in ALLOWED or key not in PAIR_ONLY:
        fail("unsupported H3 video inpaint option " + key + " " + val)
    if key == "--sampler" and val not in ("auto", "euler"):
        fail("video inpaint supports only the Euler sampler (auto/euler); LCM is unavailable")
    if key == "--lora" and val != "none":
        fail("video inpaint does not support LoRA adapters; use --lora none")
    if key == "--step-cache" and val != "off":
        fail("video inpaint requires --step-cache off")
    if key == "--facefix" and val not in ("on", "1", "true", "off", "0", "false"):
        fail("--facefix expects on or off, got " + val)
    if key in ("--step-cache-thresh", "--step-cache-alpha", "--video-preset", "--knots",
               "--first-frame", "--last-frame", "--ref"):
        fail(key + " is unavailable for video inpaint")
    if key == "--pix-fmt" and val not in ("yuv420p", "yuv444p"):
        fail("--pix-fmt expects yuv420p or yuv444p")
    if key == "--preview" and val not in ("on", "off", "auto", "ascii", "ansi"):
        fail("--preview value invalid")
    vals[key] = val

canvas = vals.get("--canvas")
if not canvas:
    fail("video inpaint requires --canvas VIDEO")
if not vals.get("--prompt"):
    fail("missing --prompt")
if out is None:
    fail("video render requires -o FILE.mp4")
if Path(out).suffix.lower() != ".mp4":
    fail("expected .mp4 output")
canvas_low = canvas.lower()
if canvas_low.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
    fail("video inpaint requires a video --canvas; image canvases use the existing image renderer")
if canvas_low.endswith(".safetensors"):
    fail("latent .safetensors canvases are not supported by video inpaint")
if not Path(canvas).is_file():
    fail("canvas not found")
if Path(out).resolve() == Path(canvas).resolve():
    fail("output equals canvas")
if Path(out).exists():
    fail("output already exists")
prompt_arg = vals["--prompt"]
if prompt_arg.startswith("@"):
    if not Path(prompt_arg[1:]).is_file():
        fail("prompt file not found")

mask_raw = vals.get("--mask")
facefix = vals.get("--facefix", "off") in ("on", "1", "true")
mask = None
if facefix and not mask_raw:
    fail("--facefix requires --mask <mask.png|mask.mp4>")
if mask_raw:
    sep = max(mask_raw.rfind("/"), mask_raw.rfind("\\"))
    base_start = sep + 1
    tail = mask_raw[base_start:]
    parts = tail.split(":")
    name = parts[0]
    if not name:
        fail("bad mask spec")
    mask_path = mask_raw[:base_start + len(name)]
    invert = False
    grow = 0
    feather = 0
    for raw in parts[1:]:
        if not raw:
            continue
        low = raw.lower()
        if low in ("invert", "inv"):
            invert = True
        elif low.startswith("grow="):
            try:
                grow = int(raw[5:])
            except ValueError:
                fail("bad grow")
            if not 0 <= grow <= 512:
                fail("mask radius must be 0..512 pixels")
        elif low.startswith("feather="):
            try:
                feather = int(raw[8:])
            except ValueError:
                fail("bad feather")
            if not 0 <= feather <= 512:
                fail("mask radius must be 0..512 pixels")
        else:
            fail("unknown mask modifier " + raw)
    if not Path(mask_path).is_file():
        fail("mask file not found: " + mask_path)
    low = mask_path.lower()
    if low.endswith(".bmp"):
        fail("mask image format .bmp is unavailable; use PNG, JPEG or WebP (BMP decoding is not enabled in this build)")
    if low.endswith((".png", ".jpg", ".jpeg", ".webp")):
        mask_is_video = False
    else:
        meta_m = probe(mask_path, vals["--ffprobe"])
        if not any(s.get("codec_type") == "video" for s in meta_m.get("streams", [])):
            fail("mask video has no decoded frames")
        mask_is_video = True
    mask = {"path": mask_path, "invert": invert, "grow": grow, "feather": feather,
            "video": mask_is_video}

denoise = float(vals.get("--denoise", "1.0"))
if not (0.0 < denoise <= 1.0):
    fail("--denoise must be finite and in (0, 1]")
diff = vals.get("--diff-diffusion", "auto").lower()
if diff == "on":
    fail("--diff-diffusion on is unsupported")
if diff not in ("auto", "off"):
    fail("--diff-diffusion expects auto, on or off")
if diff == "auto" and mask and (mask["grow"] > 0 or mask["feather"] > 0 or mask["video"]):
    fail("--diff-diffusion auto with a soft mask needs per-row timestep modulation")

frames = None
if "--frames" in vals:
    frames = int(vals["--frames"])
    if frames < 2:
        fail("video inpaint requires --frames >= 2")
size = vals.get("--size")
if not size:
    fail("use --size WIDTHxHEIGHT")
w_s, h_s = size.lower().split("x")
w, h = int(w_s), int(h_s)
if w % 32 or h % 32 or w < 64 or h < 64 or w > 4096 or h > 4096:
    fail("--size for video inpaint must be 64..4096 with both sides divisible by 32")
seed = int(vals.get("--seed", "-1"))
steps = int(vals.get("--steps", "25"))
shift = vals.get("--shift", "6/3")
try:
    sv, sa = map(float, shift.split("/"))
except ValueError:
    fail("use --shift video/audio")
if steps < 1 or sv <= 0 or sa <= 0:
    fail("bad steps/shift")
cfg = float(vals.get("--cfg", "1"))
if cfg < 1.0 or (cfg > 1.0) != ("--prompt-neg" in vals):
    fail("use --cfg 1 or --cfg >1 with --prompt-neg")
crf = int(vals.get("--crf", "18"))
if not 0 <= crf <= 51:
    fail("bad crf")

audio_raw = vals.get("--audio", "auto").lower()
if audio_raw not in ("auto", "canvas", "forced", "generate", "none"):
    if Path(audio_raw).resolve() == Path(canvas).resolve():
        audio_raw = "canvas"
    else:
        fail("video inpaint --audio accepts auto, canvas, forced, generate or none")
ffprobe = vals["--ffprobe"]
ffmpeg = vals["--ffmpeg"]
canvas_meta = probe(canvas, ffprobe)
streams = canvas_meta.get("streams", [])
vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
if vstream is None:
    fail("media has no video stream")
if audio_raw in ("auto", "canvas", "forced"):
    if astream is None:
        fail("video inpaint --audio auto/canvas needs the canvas video's soundtrack; pass --audio generate or --audio none")
    ch = int(astream.get("channels") or 0)
    if ch not in (1, 2):
        fail("canvas audio must be mono or stereo")
    try:
        vs = float(vstream.get("start_time"))
        as_ = float(astream.get("start_time"))
    except (TypeError, ValueError):
        fail("canvas video/audio timestamps are missing; cannot verify soundtrack synchronization")
    if abs(vs - as_) > 0.001:
        fail("canvas video and audio start times differ by more than 1 ms")
if audio_raw != "none" and "--audio-vae" not in vals:
    fail("audio inpaint requires --audio-vae")

capture = os.environ.get("FAKE_TELA_CAPTURE", "")
if capture:
    Path(capture).write_text(json.dumps({
        "argv": argv,
        "parsed": vals,
        "out": out,
        "mask": mask,
        "facefix": facefix,
        "quant_attn": quant_attn,
        "prompt_text": Path(prompt_arg[1:]).read_text(encoding="utf-8") if prompt_arg.startswith("@") else prompt_arg,
    }), encoding="utf-8")

fail_mode = os.environ.get("FAKE_TELA_FAIL", "")
if fail_mode == "exit1":
    Path(out).write_bytes(b"partial output before failure")
    fail("simulated engine failure", 1)

n_out = frames
if fail_mode == "wrong_frames" and frames > 2:
    n_out = frames - 1
dur = n_out / 24.0
want_audio = audio_raw != "none" and fail_mode != "no_audio"
cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
       "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate=24:duration={dur:.6f}"]
if want_audio:
    cmd += ["-f", "lavfi", "-i", f"sine=frequency=660:sample_rate=32000:duration={dur:.6f}"]
cmd += ["-t", f"{dur:.6f}", "-c:v", "libx264", "-pix_fmt", "yuv420p"]
if want_audio:
    cmd += ["-c:a", "aac", "-ac", "2", "-ar", "32000"]
else:
    cmd += ["-an"]
cmd += [out]
p = subprocess.run(cmd, capture_output=True, text=True)
if p.returncode != 0:
    print(p.stderr, file=sys.stderr)
    raise SystemExit(p.returncode)
print("H3 inpaint done")
raise SystemExit(0)
'''


class RocmVideoInpaintOfflineTests(unittest.TestCase):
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
        self._tmp = tempfile.TemporaryDirectory(prefix="rocm video inpaint offline-")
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
        for rel in (
            "diffusion_models/minimax-h3-fl2va-int4.safetensors",
            "diffusion_models/minimax-h3-ref2va-int4.safetensors",
            "text_encoders/qwen3vl_int8.safetensors",
            "text_encoders/qwen25_tokenizer/vocab.json",
            "text_encoders/qwen25_tokenizer/merges.txt",
            "vae/minimax_h3_video_vae_int8_convrot.safetensors",
            "vae/minimax_h3_audio_vae_fp32.safetensors",
        ):
            fp = self.models_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(b"simulated weight placeholder")
        self.cfg_file = self.root / "studio_config.json"
        self.cfg_file.write_text(json.dumps({
            "models_dir": str(self.models_dir), "comfyui_fallback": False, "gpu_device": 0,
            "auto_check_update": False, "llm_auto_analyze": False,
            "ram_budget_mode": "off",
        }), encoding="utf-8")
        self.capture = self.root / "tela_capture.json"
        self.sources = self.root / "sources with space"
        self.sources.mkdir()
        self.canvas_audio = self.sources / "canvas audio clip with space.mp4"
        self.canvas_silent = self.sources / "canvas silent clip with space.mp4"
        self.canvas_short = self.sources / "canvas short clip with space.mp4"
        self.mask_png = self.sources / "mask image with space.png"
        self.mask_video = self.sources / "mask clip with space.mp4"
        self._make_video(self.canvas_audio, 160, 120, 1.0, with_audio=True)
        self._make_video(self.canvas_silent, 160, 120, 1.0, with_audio=False)
        self._make_video(self.canvas_short, 160, 120, 0.5, with_audio=True)
        self._make_mask_png(self.mask_png)
        self._make_video(self.mask_video, 256, 256, 1.0, with_audio=False)
        self.server = None
        self._thread = None
        self._stack = None

    def tearDown(self):
        if self.server is not None:
            self.server.should_exit = True
            if self._thread:
                self._thread.join(timeout=5)
        if self._stack is not None:
            self._stack.close()
        self._tmp.cleanup()

    def _make_video(self, path, width, height, duration, *, with_audio):
        cmd = [
            self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc=size={width}x{height}:rate=24:duration={duration}",
        ]
        if with_audio:
            cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={duration}"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
        if with_audio:
            cmd += ["-c:a", "aac"]
        cmd += ["-t", f"{duration}", str(path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        meta = self._probe(path)
        self.assertEqual((meta["width"], meta["height"]), (width, height), meta)
        self.assertEqual(meta["has_audio"], with_audio, meta)

    def _make_mask_png(self, path):
        proc = subprocess.run([
            self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=white:size=256x256", "-frames:v", "1", str(path),
        ], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(path.is_file())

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
        vf = int(v.get("nb_frames") or 0)
        dur = float((data.get("format") or {}).get("duration") or 0)
        if vf <= 0 and dur > 0:
            vf = int(round(dur * 24))
        return {
            "width": int(v.get("width") or 0), "height": int(v.get("height") or 0),
            "has_audio": bool(a), "codec": v.get("codec_name", ""),
            "duration": dur, "frames": vf,
        }

    def _fake_scan(self, models_path=None, gpu_cc=0, extra_roots=None, tela_version="", **_kw):
        m = self.models_dir
        return {
            "available_dit": [
                {"filename": "minimax-h3-fl2va-int4.safetensors", "role": "fl2va",
                 "precision": "int4", "rocm_video_int4": True,
                 "abs_path": str(m / "diffusion_models/minimax-h3-fl2va-int4.safetensors")},
                {"filename": "minimax-h3-ref2va-int4.safetensors", "role": "ref2va",
                 "precision": "int4", "rocm_video_int4": True,
                 "abs_path": str(m / "diffusion_models/minimax-h3-ref2va-int4.safetensors")},
            ],
            "available_text_encoders": [
                {"filename": "qwen3vl_int8.safetensors", "precision": "int8",
                 "abs_path": str(m / "text_encoders/qwen3vl_int8.safetensors")},
            ],
            "catalog": [
                {"id": "video_vae_int8", "installed": True,
                 "abs_path": str(m / "vae/minimax_h3_video_vae_int8_convrot.safetensors")},
                {"id": "audio_vae_fp32", "installed": True,
                 "abs_path": str(m / "vae/minimax_h3_audio_vae_fp32.safetensors")},
            ],
            "available_loras": [], "available_image_vaes": [],
            "available_refmods": [], "available_dwd_adapters": [],
            "incompatible_dit": [], "has_h3_image_dit": False,
            "has_viggle_remake_swap": False, "has_viggle_remake_edit": False,
            "ready_for_image": False, "ready_for_video": False, "ready_for_swap": False,
            "ready_for_upscale": False, "core_ready": False,
        }

    def _start(self, *, caps=None, arch="gfx1100"):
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

    def _enter_isolated(self, *, caps=None, arch="gfx1100"):
        self._stack = ExitStack()
        stack = self._stack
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
        env_patch = {
            "FAKE_TELA_CAPTURE": str(self.capture),
            "FAKE_TELA_CAPS_JSON": json.dumps(caps or {}),
            "FAKE_TELA_ARCH": arch,
        }
        stack.enter_context(patch.dict(os.environ, env_patch))
        old_route.app.directory = str(self.out_dir)
        old_route.app.all_directories = [str(self.out_dir)]

    def _upload(self, source, mime="video/mp4"):
        resp = self.session.post(
            self.base + "/api/upload",
            files={"file": (source.name, source.read_bytes(), mime)},
            timeout=10,
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertTrue(data.get("path"))
        self.assertIn(" ", data["path"])
        return data

    def _payload(self, canvas_path, **overrides):
        data = {
            "checkpoint": "auto", "lora": "none", "lora_strength": 1, "lora_mode": "auto",
            "lora2": "", "lora2_strength": 0.8, "extra_loras": [], "dwd_adapter": "",
            "text_encoder": "", "dit_quant": "auto", "attn_quant": "auto",
            "vae_enc_quant": "auto", "vae_dec_quant": "auto", "cuda_graph": "auto",
            "ref_vlm_drop": "auto", "ref_cache": "off", "crf": 18, "pix_fmt": "yuv444p",
            "prompt": "把背景替换为雨天街道", "prompt_neg": "", "keep_raw_prompt": False,
            "video_submode": "inpaint", "ref_image": "", "ref_items": [],
            "first_frame": "", "last_frame": "", "audio_file": "",
            "canvas_path": canvas_path, "mask_path": "",
            "dub_video": "", "extend_clip": "", "extend_frames": 0, "extend_at": None,
            "extend_no_audio": False, "extend_soft": False,
            "mask_invert": True, "mask_grow": 4, "mask_feather": 8,
            "denoise": 0.72, "diff_diffusion": "off", "facefix": False,
            "refmods": [], "shots": [], "shots_follow_first": True, "shots_split_export": False,
            "aspect": "custom", "mp": "0.98", "size": "256x256", "seconds": 1.0,
            "sampler": "euler", "steps": 25, "cfg": 1.0, "shift": "6/3", "knots": "",
            "spark_mode": "off", "spark_reblock_reuse": "on", "spark_tau": None,
            "spark_warmup": None, "spark_min_rows": None, "step_cache": "off",
            "window_mode": "off", "window_frames": 141, "window_overlap": 39,
            "window_blend": "auto", "window_rope": "local", "audio_mode": "forced",
            "seed": 42, "out_name": "inpaint out with space.mp4",
            "batch_count": 1, "batch_seed_mode": "random",
            "upscaler": "off", "upscaler_scale": 2, "upscaler_quant": "int8",
            "upscaler_detail": 1.0, "upscaler_interval": 15, "upscaler_color_fix": "lab",
            "upscaler_tile": 0, "latent_upscaler": "off", "latent_upscaler_mode": "split",
            "latent_upscaler_s1": 0, "latent_upscaler_s2": 0,
            "latent_upscaler_split_sigma": None, "latent_upscaler_denoise": 0.45,
            "latent_upscaler_scale": 2.0, "latent_upscaler_size": "",
            "controlnet": "off", "control_media": "", "controlnet_strength": 1.0,
            "controlnet_start": 0.0, "controlnet_end": 1.0, "dials": [],
            "guidance": "", "slg": "", "refiner_residency": "auto",
            "metadata_mode": "embed", "extra_args": "", "expert_override": False,
        }
        data.update(overrides)
        return data

    def _preview(self, payload):
        resp = self.session.post(
            self.base + "/api/preview-cmd",
            json={"task": "video", "mode": "pro", "fresh": True, "params": payload},
            timeout=10,
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    def _history_items(self):
        return self.session.get(self.base + "/api/history?kind=video", timeout=5).json()["items"]

    def _submit_and_wait(self, payload):
        before_ids = {it.get("id") for it in self._history_items()
                      if it.get("status") in ("done", "failed", "canceled")}
        resp = self.session.post(self.base + "/api/generate/video", json=payload, timeout=10)
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertTrue(resp.json().get("ok"))
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            items = self._history_items()
            fresh = [it for it in items
                     if it.get("status") in ("done", "failed", "canceled") and it.get("id") not in before_ids]
            if fresh:
                return fresh[0]
            time.sleep(0.15)
        self.fail("queue task did not finish")

    def _check_no_temp_prompts(self):
        self.assertEqual(list((self.out_dir / "cache").glob("*prompt.txt")), [])

    # ------------------------------------------------------------------
    def test_http_preview_and_page_payload_with_png_mask_and_forced_audio(self):
        self._enter_isolated()
        status = self._start()
        self.assertTrue(status["env"]["doctor"]["capabilities"]["video_inpaint"])
        self.assertTrue(status["models"]["rocm_video_inpaint_supported"])
        self.assertTrue(status["models"]["rocm_video_inpaint_ready"])
        self.assertEqual(status["models"]["rocm_video_inpaint_missing"], [])

        canvas = self._upload(self.canvas_audio)
        mask = self._upload(self.mask_png, mime="image/png")
        payload = self._payload(canvas["path"], mask_path=mask["path"], out_name="inpaint out with space.mp4")
        preview = self._preview(payload)
        self.assertEqual(preview["conflicts"], [])
        self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
        argv = shlex.split(preview["cmd_display"])
        self.assertEqual(argv[0], str(self.bin_dir / "tela"))
        for flag, value in [
            ("--canvas", canvas["path"]),
            ("--mask", f"{mask['path']}:invert:grow=4:feather=8"),
            ("--denoise", "0.72"), ("--diff-diffusion", "off"), ("--audio", "forced"),
            ("--tokenizer", str(self.models_dir / "text_encoders" / "qwen25_tokenizer")),
            ("--size", "256x256"), ("--frames", "24"), ("--steps", "25"),
            ("--shift", "6/3"), ("--cfg", "1"), ("--seed", "42"),
            ("--sampler", "euler"), ("--crf", "18"), ("--pix-fmt", "yuv444p"),
            ("--ffmpeg", str(self.bin_dir / "ffmpeg")),
            ("--ffprobe", str(self.bin_dir / "ffprobe")),
        ]:
            self.assertIn(flag, argv, flag)
            self.assertEqual(argv[argv.index(flag) + 1], value, flag)
        for banned in ("--lora", "--step-cache", "--video-preset", "--knots", "--facefix",
                       "--first-frame", "--last-frame", "--ref", "--spark", "--gpu-limit",
                       "--spill-dir"):
            self.assertNotIn(banned, argv)
        self.assertIn(" ", canvas["path"])
        self.assertIn(" ", mask["path"])
        self.assertIn(" ", argv[argv.index("--tokenizer") + 1])
        self.assertEqual(preview["effective"]["frames"], 24)
        self.assertEqual(preview["effective"]["padded_frames"], 39)
        self.assertFalse(preview["effective"]["device_validated"])

        item = self._submit_and_wait(payload)
        self.assertEqual(item["status"], "done", item)
        result = item["result"]
        out_file = Path(result["path"])
        self.assertTrue(out_file.is_file())
        self.assertIn(" ", str(out_file))
        out_meta = self._probe(out_file)
        self.assertEqual((out_meta["width"], out_meta["height"]), (256, 256), out_meta)
        self.assertEqual(out_meta["frames"], 24, out_meta)
        self.assertTrue(out_meta["has_audio"], out_meta)
        served = self.session.get(self.base + result["url"], timeout=10)
        self.assertEqual(served.status_code, 200)
        self.assertGreater(len(served.content), 1000)

        meta = json.loads(out_file.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["video_submode"], "inpaint")
        self.assertEqual(meta["delivered_frames"], 24)
        self.assertEqual(meta["sampling_frames"], 39)
        self.assertEqual(meta["requested_frames"], 24)
        self.assertEqual(meta["diff_diffusion"], "off")
        self.assertEqual(meta["denoise"], 0.72)
        self.assertEqual(meta["mask_grow"], 4)
        self.assertEqual(meta["mask_feather"], 8)
        self.assertTrue(meta["inpaint_mask_invert"])
        self.assertFalse(meta["inpaint_device_validated"])
        self.assertEqual(meta["rocm_workflow"], "Video Inpaint")

        cap = json.loads(self.capture.read_text(encoding="utf-8"))
        self.assertEqual(cap["argv"][1], "render")
        self.assertEqual(cap["parsed"]["--canvas"], canvas["path"])
        self.assertEqual(cap["parsed"]["--mask"], f"{mask['path']}:invert:grow=4:feather=8")
        self.assertEqual(cap["parsed"]["--audio"], "forced")
        self.assertEqual(cap["parsed"]["--diff-diffusion"], "off")
        self.assertEqual(cap["parsed"]["--tokenizer"],
                         str(self.models_dir / "text_encoders" / "qwen25_tokenizer"))
        self.assertEqual(cap["out"], str(out_file))
        self.assertEqual(cap["prompt_text"], payload["prompt"])
        self.assertEqual(cap["mask"], {"path": mask["path"], "invert": True, "grow": 4,
                                       "feather": 8, "video": False})
        self._check_no_temp_prompts()

    def test_http_video_mask_generate_silent_none_and_short_canvas_clamp(self):
        self._enter_isolated()
        self._start()
        # Video mask + modifiers + generated audio on a short 0.5s canvas:
        # requested 1.0s (24 frames) must be clamped to the 12-frame canvas.
        short = self._upload(self.canvas_short)
        vmask = self._upload(self.mask_video)
        payload = self._payload(
            short["path"], mask_path=vmask["path"], mask_invert=False, mask_grow=2,
            mask_feather=3, diff_diffusion="off", audio_mode="generate",
            seconds=1.0, out_name="short video mask out.mp4",
        )
        preview = self._preview(payload)
        self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
        self.assertEqual(preview["effective"]["frames"], 12)
        self.assertEqual(preview["effective"]["padded_frames"], 22)
        argv = shlex.split(preview["cmd_display"])
        self.assertEqual(argv[argv.index("--mask") + 1],
                         f"{vmask['path']}:grow=2:feather=3")
        self.assertEqual(argv[argv.index("--frames") + 1], "12")
        item = self._submit_and_wait(payload)
        self.assertEqual(item["status"], "done", item)
        out_file = Path(item["result"]["path"])
        out_meta = self._probe(out_file)
        self.assertEqual((out_meta["width"], out_meta["height"]), (256, 256), out_meta)
        self.assertEqual(out_meta["frames"], 12, out_meta)
        self.assertTrue(out_meta["has_audio"], out_meta)
        meta = json.loads(out_file.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["requested_frames"], 24)
        self.assertEqual(meta["delivered_frames"], 12)
        self.assertEqual(meta["sampling_frames"], 22)
        cap = json.loads(self.capture.read_text(encoding="utf-8"))
        self.assertEqual(cap["parsed"]["--frames"], "12")
        self.assertEqual(cap["parsed"]["--audio"], "generate")
        self.assertEqual(cap["mask"]["video"], True)
        self.assertEqual(cap["mask"]["grow"], 2)

        # Silent canvas with --audio none and no mask produces a silent file.
        silent = self._upload(self.canvas_silent)
        payload2 = self._payload(
            silent["path"], mask_path="", mask_grow=0, mask_feather=0,
            mask_invert=False, audio_mode="none", diff_diffusion="auto",
            out_name="silent no mask out.mp4",
        )
        preview2 = self._preview(payload2)
        self.assertTrue(preview2["readiness"]["ready"], preview2["readiness"])
        argv2 = shlex.split(preview2["cmd_display"])
        self.assertEqual(argv2[argv2.index("--audio") + 1], "none")
        self.assertNotIn("--audio-vae", argv2)
        self.assertNotIn("--mask", argv2)
        item2 = self._submit_and_wait(payload2)
        self.assertEqual(item2["status"], "done", item2)
        out2 = Path(item2["result"]["path"])
        meta2 = self._probe(out2)
        self.assertEqual((meta2["width"], meta2["height"]), (256, 256), meta2)
        self.assertEqual(meta2["frames"], 24, meta2)
        self.assertFalse(meta2["has_audio"], meta2)
        self._check_no_temp_prompts()

    def test_http_facefix_capability_preview_submit_and_gates(self):
        self._enter_isolated(caps={
            "video_inpaint_facefix": True,
            "video_inpaint_facefix_min_mp": 0.26,
            "video_inpaint_facefix_spatial_multiple": 32,
            "video_inpaint_facefix_explicit_megapixels": False,
            "video_inpaint_facefix_device_validated": False,
        })
        status = self._start()
        models = status["models"]
        self.assertTrue(models["rocm_video_inpaint_supported"])
        self.assertTrue(models["rocm_video_inpaint_facefix_supported"])
        self.assertTrue(models["rocm_video_inpaint_facefix_ready"])
        self.assertEqual(models["rocm_video_inpaint_facefix_missing"], [])
        self.assertEqual(models["rocm_video_inpaint_facefix_min_mp"], 0.26)
        self.assertEqual(models["rocm_video_inpaint_facefix_spatial_multiple"], 32)
        self.assertFalse(models["rocm_video_inpaint_facefix_device_validated"])

        canvas = self._upload(self.canvas_audio)
        mask = self._upload(self.mask_png, mime="image/png")
        payload = self._payload(canvas["path"], mask_path=mask["path"], facefix=True,
                                out_name="facefix out with space.mp4")
        preview = self._preview(payload)
        self.assertEqual(preview["conflicts"], [])
        self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
        argv = shlex.split(preview["cmd_display"])
        self.assertEqual(argv.count("--facefix"), 1)
        f_idx = argv.index("--facefix")
        self.assertTrue(argv[f_idx + 1].startswith("-"), argv[f_idx:f_idx + 2])
        self.assertNotIn("--megapixels", argv)
        self.assertEqual(argv[argv.index("--canvas") + 1], canvas["path"])
        self.assertEqual(argv[argv.index("--mask") + 1],
                         f"{mask['path']}:invert:grow=4:feather=8")
        self.assertEqual(argv[argv.index("--tokenizer") + 1],
                         str(self.models_dir / "text_encoders" / "qwen25_tokenizer"))
        self.assertEqual(argv[argv.index("--denoise") + 1], "0.72")
        self.assertEqual(argv[argv.index("--audio") + 1], "forced")
        self.assertEqual(argv[argv.index("--frames") + 1], "24")
        self.assertEqual(argv[argv.index("--sampler") + 1], "euler")
        eff = preview["effective"]
        self.assertTrue(eff["video_inpaint"])
        self.assertEqual(eff["canvas"], canvas["path"])
        self.assertTrue(eff["facefix"])
        self.assertEqual(eff["facefix_min_mp"], 0.26)
        self.assertEqual(eff["facefix_spatial_multiple"], 32)
        self.assertFalse(eff["facefix_device_validated"])
        item = self._submit_and_wait(payload)
        self.assertEqual(item["status"], "done", item)
        out_file = Path(item["result"]["path"])
        out_meta = self._probe(out_file)
        self.assertEqual((out_meta["width"], out_meta["height"]), (256, 256), out_meta)
        self.assertEqual(out_meta["frames"], 24, out_meta)
        self.assertTrue(out_meta["has_audio"], out_meta)
        meta = json.loads(out_file.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["video_submode"], "inpaint")
        self.assertTrue(meta["inpaint_facefix"])
        self.assertEqual(meta["inpaint_facefix_min_mp"], 0.26)
        self.assertEqual(meta["inpaint_facefix_spatial_multiple"], 32)
        self.assertFalse(meta["inpaint_facefix_device_validated"])
        cap = json.loads(self.capture.read_text(encoding="utf-8"))
        self.assertEqual(cap["argv"].count("--facefix"), 1)
        self.assertEqual(cap["parsed"]["--facefix"], "on")
        self.assertEqual(cap["parsed"]["--mask"], f"{mask['path']}:invert:grow=4:feather=8")
        self.assertEqual(cap["parsed"]["--tokenizer"],
                         str(self.models_dir / "text_encoders" / "qwen25_tokenizer"))
        self.assertEqual(cap["mask"]["path"], mask["path"])
        self._check_no_temp_prompts()

        # Missing mask and explicit megapixels are rejected readably before the queue.
        bad_mask = self._payload(canvas["path"], mask_path="", facefix=True,
                                 out_name="facefix no mask.mp4")
        resp = self.session.post(self.base + "/api/generate/video", json=bad_mask, timeout=10)
        self.assertEqual(resp.status_code, 400, resp.text)
        self.assertIn("FaceFix", resp.text)
        self.assertIn("--mask", resp.text)
        bad_mp = self._payload(canvas["path"], mask_path=mask["path"], facefix=True,
                               megapixels="0.5", out_name="facefix mp.mp4")
        resp2 = self.session.post(self.base + "/api/generate/video", json=bad_mp, timeout=10)
        self.assertEqual(resp2.status_code, 400, resp2.text)
        self.assertIn("megapixels", resp2.text)

    def test_errors_and_failed_outputs_are_cleaned_up(self):
        self._enter_isolated()
        self._start()
        canvas = self._upload(self.canvas_audio)
        mask = self._upload(self.mask_png, mime="image/png")
        videos_dir = self.out_dir / "videos"
        before = {p.name for p in videos_dir.iterdir()}

        # Engine exits non-zero after writing a partial output.
        with patch.dict(os.environ, {"FAKE_TELA_FAIL": "exit1"}):
            payload = self._payload(canvas["path"], mask_path=mask["path"],
                                    out_name="fail exit clip.mp4")
            item = self._submit_and_wait(payload)
        self.assertEqual(item["status"], "failed", item)
        self.assertEqual({p.name for p in videos_dir.iterdir()}, before)
        self._check_no_temp_prompts()

        # Engine returns 0 but with the wrong frame count; worker validation rejects and cleans up.
        with patch.dict(os.environ, {"FAKE_TELA_FAIL": "wrong_frames"}):
            payload = self._payload(canvas["path"], mask_path=mask["path"],
                                    out_name="fail frames clip.mp4")
            item = self._submit_and_wait(payload)
        self.assertEqual(item["status"], "failed", item)
        self.assertEqual({p.name for p in videos_dir.iterdir()}, before)
        self._check_no_temp_prompts()

        # Explicitly conflicting options never reach the engine and get a readable 400.
        bad = self._payload(canvas["path"], mask_path=mask["path"], diff_diffusion="on")
        resp = self.session.post(self.base + "/api/generate/video", json=bad, timeout=10)
        self.assertEqual(resp.status_code, 400, resp.text)
        self.assertIn("diff-diffusion on", resp.text)
        bad2 = self._payload(canvas["path"], mask_path=mask["path"], facefix=True)
        resp2 = self.session.post(self.base + "/api/generate/video", json=bad2, timeout=10)
        self.assertEqual(resp2.status_code, 400, resp2.text)
        self.assertIn("FaceFix", resp2.text)
        self.assertEqual({p.name for p in videos_dir.iterdir()}, before)

    def test_old_or_non_gfx1100_engine_is_gated_with_readable_reason(self):
        # Non-gfx1100 engine: capabilities may still advertise video_inpaint, but
        # the gfx1100-only gate disables readiness and rejects preview/submit.
        self._enter_isolated(arch="gfx1030")
        status = self._start()
        models = status["models"]
        self.assertFalse(models["rocm_video_inpaint_supported"])
        self.assertFalse(models["rocm_video_inpaint_ready"])
        canvas = self._upload(self.canvas_audio)
        payload = self._payload(canvas["path"])
        preview = self._preview(payload)
        self.assertFalse(preview["readiness"]["ready"])
        self.assertTrue(any("gfx1100" in r for r in preview["readiness"]["reasons"]),
                        preview["readiness"])
        resp = self.session.post(self.base + "/api/generate/video", json=payload, timeout=10)
        self.assertEqual(resp.status_code, 400, resp.text)
        self.assertIn("gfx1100", resp.text)
        self.assertEqual([], [it for it in self._history_items() if it.get("status") in ("done", "failed")])

        # Old engine without capabilities.video_inpaint.
        self.server.should_exit = True
        self._thread.join(timeout=5)
        self.server = None
        self._stack.close()
        self._stack = None
        self._enter_isolated(caps={"video_inpaint": False})
        status2 = self._start()
        self.assertFalse(status2["env"]["doctor"]["capabilities"]["video_inpaint"])
        self.assertFalse(status2["models"]["rocm_video_inpaint_supported"])
        self.assertFalse(status2["models"]["rocm_video_inpaint_ready"])
        preview2 = self._preview(payload)
        self.assertFalse(preview2["readiness"]["ready"])
        self.assertTrue(any("video_inpaint" in r for r in preview2["readiness"]["reasons"]),
                        preview2["readiness"])
        resp2 = self.session.post(self.base + "/api/generate/video", json=payload, timeout=10)
        self.assertEqual(resp2.status_code, 400, resp2.text)
        self.assertIn("video_inpaint", resp2.text)


if __name__ == "__main__":
    unittest.main()
