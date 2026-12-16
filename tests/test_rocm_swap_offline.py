"""Offline isolated Studio walk-through for ROCm Viggle Remake Swap.

Starts the real FastAPI app, queue, worker and HTTP routes on 127.0.0.1 with
only stdlib fake tela/ffmpeg/ffprobe executables and a controlled model scan.
No real model, GPU, network, user config, user service or external path is used.
"""
import copy
import json
import os
import socket
import stat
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
import json, os, sys, time
from pathlib import Path
argv = sys.argv[1:]
if argv[:1] == ["--version"]:
    print("tela 0.1.0-rocm")
    raise SystemExit(0)
if argv[:1] == ["render"] and "--help" in argv:
    print("fake tela render help")
    raise SystemExit(0)
if argv[:1] == ["doctor"]:
    print(json.dumps({
        "backend": "rocm",
        "gpu": {"name": "Simulated Radeon gfx1100", "arch": "gfx1100", "device": 0,
                "vram_total_mb": 16384, "vram_free_mb": 15000,
                "driver_version": 0, "runtime_version": 0, "support": "native"},
        "gpus": [{"device": 0, "name": "Simulated Radeon gfx1100", "arch": "gfx1100",
                  "vram_total_mb": 16384, "vram_free_mb": 15000}],
        "capabilities": {
            "swap": True,
            "swap_engines": [e for e in os.environ.get("FAKE_TELA_SWAP_ENGINES", "viggle_swap").split(",") if e],
            "swap_cli": "remake-swap",
            "swap_attention": ["bf16", "bf16-wmma", "int8", "ck-int8-tiled"],
            "inpaint": True, "dit_quant": ["w4a8", "int8"],
        },
        "models": {"roots": [], "write_dir": "", "checkpoints": []},
        "host": {"ram_total_mb": 65536, "ram_avail_mb": 50000, "os": "linux"},
        "assets": {"presets": []},
        "spill": {"dir": "", "writable": True},
        "cache": {"subdirs": []},
    }))
    raise SystemExit(0)
if argv[:1] == ["remake-swap"]:
    stage = argv[argv.index("--stage") + 1] if "--stage" in argv else ""
    cap = os.environ.get("FAKE_TELA_CAPTURE", "")
    if cap:
        Path(cap).write_text(json.dumps({
            "argv": argv, "stage": stage, "cwd": os.getcwd(),
            "env": {k: os.environ.get(k) for k in (
                "TELA_SWAP_MEMORY", "TELA_VIDEO_CHUNK", "TELA_VIDEO_GEMM",
                "TELA_PREVIEW_PROTO", "TELA_VIDEO_PROFILE", "TELA_VIDEO_GPU_EVENTS",
                "TELA_BLOCK_TRACE")},
        }), encoding="utf-8")
    if stage != "render":
        print("Swap 0/6 check ok")
        raise SystemExit(0)
    size = argv[argv.index("--size") + 1]
    frames = int(argv[argv.index("--frames") + 1])
    out = Path(argv[argv.index("-o") + 1])
    slow = os.environ.get("FAKE_TELA_SLOW") == "1"
    sys.stdout.write("\x1b[?25lSwap 1/6 loading model\n")
    sys.stdout.flush()
    time.sleep(2.0 if slow else 0.25)
    sys.stdout.write("block 10/50\n")
    sys.stdout.flush()
    time.sleep(2.0 if slow else 0.25)
    sys.stdout.write("Swap 6/6 done 6/6\n\x1b[?25h\n")
    sys.stdout.flush()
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


class RocmSwapOfflineStudioTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.bin_dir = self.root / "bin"
        self.out_dir = self.root / "outputs"
        for sub in ("uploads", "swaps", "videos", "images", "upscales", "cache"):
            (self.out_dir / sub).mkdir(parents=True, exist_ok=True)
        self.bin_dir.mkdir()
        for name, body in (("tela", FAKE_TELA), ("ffmpeg", FAKE_FFMPEG), ("ffprobe", FAKE_FFPROBE)):
            p = self.bin_dir / name
            p.write_text(body, encoding="utf-8")
            p.chmod(p.stat().st_mode | stat.S_IXUSR)
        self.models_dir = self.root / "models 目录"
        self.tok_dir = self.models_dir / "text_encoders" / "qwen25_tokenizer"
        self.tok_dir.mkdir(parents=True)
        (self.tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
        (self.tok_dir / "merges.txt").write_text("", encoding="utf-8")
        self.pika_lora = self.models_dir / "loras" / "pika_h3_flex_ref2va_v1_bf16.safetensors"
        self.pika_lora.parent.mkdir(parents=True, exist_ok=True)
        self.pika_lora.write_bytes(b"pika lora")
        self.cfg_file = self.root / "studio_config.json"
        self.cfg_file.write_text(json.dumps({
            "models_dir": str(self.models_dir), "comfyui_fallback": False, "gpu_device": 0,
            "auto_check_update": False, "llm_auto_analyze": False,
        }), encoding="utf-8")
        self.capture = self.root / "tela_capture.json"
        self.scan_extra = []
        self.swap_engines_env = "viggle_swap"
        self.server = None

    def tearDown(self):
        if self.server is not None:
            self.server.should_exit = True
            if getattr(self, "_thread", None):
                self._thread.join(timeout=5)
        self._tmp.cleanup()

    def _fake_scan(self, models_path=None, gpu_cc=0, extra_roots=None, tela_version="", **_kw):
        dits = [
            {"filename": "viggle-remake-swap-int4.safetensors",
             "abs_path": str(self.models_dir / "diffusion_models" / "viggle-remake-swap-int4.safetensors"),
             "role": "remake_swap", "precision": "int4", "compatible": True, "size_gb": 8.0},
        ] + list(self.scan_extra)
        return copy.deepcopy({
            "available_dit": dits,
            "available_text_encoders": [
                {"filename": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                 "abs_path": str(self.models_dir / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
                 "precision": "int8", "size_gb": 27.1, "label": "Qwen3-VL INT8", "is_official": True},
            ],
            "catalog": [
                {"id": "video_vae_int8", "installed": True,
                 "abs_path": str(self.models_dir / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors")},
                {"id": "audio_vae_fp32", "installed": True,
                 "abs_path": str(self.models_dir / "vae" / "minimax_h3_audio_vae_fp32.safetensors")},
            ],
            "available_loras": [
                {"filename": "pika_h3_flex_ref2va_v1_bf16.safetensors",
                 "abs_path": str(self.pika_lora), "role": "ref2va",
                 "size_gb": 1.96, "from_fallback": False},
            ], "available_image_vaes": [], "available_upscalers": [],
            "available_latent_upscalers": [], "available_controlnets": [], "available_dials": [],
            "available_refmods": [], "available_dwd_adapters": [],
            "incompatible_dit": [], "has_h3_image_dit": False,
            "has_viggle_remake_swap": True,
            "has_viggle_remake_edit": any(d.get("role") == "remake_edit" for d in dits),
            "ready_for_image": False, "ready_for_video": False, "ready_for_swap": True,
            "ready_for_upscale": False, "core_ready": True,
            "qwen_tokenizer_dir": str(self.tok_dir),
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
            "FAKE_TELA_SLOW": "0",
            "FAKE_TELA_SWAP_ENGINES": self.swap_engines_env,
        }))
        old_route.app.directory = str(self.out_dir)
        old_route.app.all_directories = [str(self.out_dir)]
        return old_route, old_route_dir, old_route_dirs

    def _served_frontend(self):
        """Fetch the served page plus every ESM/CSS asset so copy checks cover the modular UI."""
        page = self.session.get(self.base + "/", timeout=5)
        self.assertEqual(page.status_code, 200)
        parts = [page.text]
        static = Path(__file__).resolve().parents[1] / "studio" / "static"
        order = json.loads((static / "js" / "module_order.json").read_text(encoding="utf-8"))
        rels = [str(rel).lstrip("/") for rel in order]
        rels += ["css/" + fp.name for fp in sorted((static / "css").glob("*.css"))]
        for rel in rels:
            asset = self.session.get(self.base + "/static/" + rel, timeout=5)
            self.assertEqual(asset.status_code, 200, rel)
            parts.append(asset.text)
        return "\n".join(parts)

    def test_http_queue_progress_playback_and_error_paths(self):
        stack = ExitStack()
        old_route = old_route_dir = old_route_dirs = None
        try:
            old_route, old_route_dir, old_route_dirs = self._enter_isolated(stack)

            status = self._start()
            env = status["env"]
            self.assertEqual(env["doctor"]["backend"], "rocm")
            self.assertEqual(env["doctor"]["gpu_arch"], "gfx1100")
            caps = env["doctor"]["capabilities"]
            self.assertTrue(caps["swap"])
            self.assertEqual(caps["swap_cli"], "remake-swap")
            self.assertEqual(caps["swap_engines"], ["viggle_swap"])
            self.assertEqual(caps["swap_attention"], ["bf16", "bf16-wmma", "int8", "ck-int8-tiled"])
            self.assertTrue(status["models"]["ready_for_swap"])
            self.assertTrue(status["models"]["qwen_tokenizer_dir"].endswith("qwen25_tokenizer"))

            # Real upload endpoint: role sheet + simulated audio-bearing 107-frame guide video.
            role_resp = self.session.post(
                self.base + "/api/upload",
                files={"file": ("Dama 完整设定图.png", b"\x89PNG\r\n\x1a\nfakepng", "image/png")},
                timeout=5,
            )
            self.assertEqual(role_resp.status_code, 200, role_resp.text)
            role = role_resp.json()
            source_meta = {
                "width": 736, "height": 1312, "nb_frames": 107,
                "duration": 107 / 24.0, "has_audio": True,
            }
            guide_resp = self.session.post(
                self.base + "/api/upload",
                files={"file": ("Cara 有声 107帧.mp4",
                                json.dumps({"fake_media": source_meta}).encode(), "video/mp4")},
                timeout=5,
            )
            self.assertEqual(guide_resp.status_code, 200, guide_resp.text)
            guide = guide_resp.json()
            self.assertTrue(guide["meta"]["has_audio"])
            self.assertEqual(guide["meta"]["nb_frames"], 107)

            payload = {
                "swap_engine": "viggle_swap", "checkpoint": "auto",
                "lora": "none", "lora_strength": 1.0, "extra_loras": [],
                "dit_quant": "auto", "attn_quant": "auto", "vae_dec_quant": "int8",
                "text_encoder": "", "ref_tokens": "full", "use_codecopsd": False,
                "ref_cache": "off", "pins": "", "keyframe_until": 0.9, "ref_mask": "",
                "role_image": role["path"], "extra_ref_images": [], "refmods": [],
                "guide_video": guide["path"], "role_desc": "a woman in a red dress",
                "target_desc": "", "custom_prompt": "A woman in a red dress walks with a bright smile.",
                "char_type": "realistic", "prompt_style": "concise",
                "is_turnaround": False, "keep_bg": True, "blur_mode": "none",
                "guide_mp": "auto", "duration_mode": "preview_5s", "start_sec": 0,
                "aspect": "auto", "mp": "0.98", "size": "auto",
                "sampler": "auto", "steps": 0, "cfg": 1.0, "shift": "", "knots": "",
                "spark_mode": "off", "spark_reblock_reuse": "off",
                "step_cache": "off", "window_mode": "auto", "window_frames": 141,
                "window_overlap": 39, "audio_mode": "auto", "frames": 39,
                "seed": 12345, "out_name": "",
                "upscaler": "off", "latent_upscaler": "off", "controlnet": "off",
                "dials": [], "extra_args": "", "expert_override": False,
            }
            pre = self.session.post(
                self.base + "/api/preview-cmd",
                json={"task": "swap", "mode": "beginner", "fresh": True, "params": payload},
                timeout=10,
            ).json()
            self.assertEqual(pre["conflicts"], [])
            self.assertTrue(pre["readiness"]["ready"], pre["readiness"])
            self.assertIn("remake-swap --stage check", pre["cmd_display"])
            for flag, value in [("--size", "736x1312"), ("--frames", "39"), ("--fit", "exact"),
                                ("--seed", "12345"), ("--quant", "attn=ck-int8-tiled"),
                                ("--guide-mp", "0.28")]:
                self.assertIn(flag, pre["cmd_display"])
                self.assertIn(value, pre["cmd_display"])
            self.assertEqual(pre["effective"]["size"], "736x1312")
            self.assertEqual(pre["effective"]["frames"], 39)

            # Page/static check: the same server serves the updated ROCm swap UI.
            frontend = self._served_frontend()
            for needle in ('id="bSwapFrames"', 'id="bSwapRocmHint"', "remake-swap",
                           'id="bSwapDur"', 'id="pSwapDur"',
                           'id="bSwapStart"', 'id="pSwapStart"',
                           'id="bSwapFrames" value="" placeholder="自动"',
                           'id="psSwapFrames" value="" placeholder="自动"',
                           '新角色照片', '正面全身 / 半身', '原动作视频',
                           '编辑参考图 #1', '修图后的关键帧', 'MP4 / MOV',
                           '<div class="lbl">输出帧数</div>', '<option value="auto">自动</option>',
                           '<div class="lbl">注意力精度 (attn)</div>',
                           '当前引擎不支持换人，请更新引擎。',
                           "return '原动作视频不含音轨'"):
                self.assertIn(needle, frontend)
            for forbidden in ('stSwapRocmNote', '有声驱动视频', '完整单张角色设定图',
                              '界面不宣称身份验证通过', 'ROCm 实验性',
                              '输出帧数 (5+17k)', '自动 (ck-int8-tiled)',
                              '需要 remake-swap', '请上传包含音轨的有声视频',
                              '.rocm-swap #bSwapDurWrap', '.rocm-swap #pSwapDurWrap',
                              'id="bSwapFrames" value="39"', 'id="psSwapFrames" value="39"'):
                self.assertNotIn(forbidden, frontend)

            submit = self.session.post(self.base + "/api/generate/swap", json=payload, timeout=10)
            self.assertEqual(submit.status_code, 200, submit.text)
            self.assertTrue(submit.json()["ok"])
            observed_progress = []
            history_item = None
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                task_state = self.session.get(self.base + "/api/task", timeout=5).json()
                if task_state.get("progress_text"):
                    observed_progress.append(task_state["progress_text"])
                hist = self.session.get(self.base + "/api/history?kind=swap", timeout=5).json()
                items = [it for it in hist["items"] if it.get("status") in ("done", "failed", "canceled")]
                if items:
                    history_item = items[0]
                    break
                time.sleep(0.12)
            self.assertIsNotNone(history_item, "queue task did not finish")
            self.assertEqual(history_item["status"], "done", history_item)
            result = history_item["result"]
            self.assertEqual(result["frames"], 39)
            self.assertEqual(result["size"], "736x1312")
            self.assertEqual(result["seed"], 12345)
            self.assertTrue(result["rocm_swap"])
            self.assertTrue(result["audio_verified"])
            self.assertFalse(result["identity_verified"])
            # Playback path: both rendered and original clips are served by the isolated Studio.
            out_video = self.session.get(self.base + result["url"], timeout=5)
            self.assertEqual(out_video.status_code, 200)
            self.assertIn(b"fake_media", out_video.content)
            self.assertEqual(self.session.get(self.base + result["orig_url"], timeout=5).status_code, 200)
            # Real subprocess env isolation + exact render command, captured by the simulated engine.
            capture = json.loads(self.capture.read_text(encoding="utf-8"))
            self.assertEqual(capture["stage"], "render")
            argv = capture["argv"]
            for flag, value in [("--checkpoint", "viggle-remake-swap-int4.safetensors"),
                                ("--size", "736x1312"), ("--frames", "39"), ("--fit", "exact"),
                                ("--seed", "12345"), ("--quant", "attn=ck-int8-tiled"),
                                ("--guide-mp", "0.28")]:
                idx = next(i for i, x in enumerate(argv) if x == flag) if flag == "--checkpoint" else argv.index(flag)
                self.assertIn(value, argv[idx + 1], (flag, argv[idx + 1]))
            guide_arg = argv[argv.index("--guide") + 1]
            self.assertTrue(guide_arg.endswith("_orig_ref.mp4"))
            self.assertEqual(capture["env"]["TELA_SWAP_MEMORY"], "compact+1536")
            self.assertEqual(capture["env"]["TELA_VIDEO_CHUNK"], "auto")
            self.assertEqual(capture["env"]["TELA_VIDEO_GEMM"], "rank4x4")
            self.assertIsNone(capture["env"]["TELA_VIDEO_PROFILE"])
            self.assertIsNone(capture["env"]["TELA_VIDEO_GPU_EVENTS"])
            self.assertNotIn("TELA_SWAP_MEMORY", os.environ)
            logs = self.session.get(self.base + "/api/logs/full", timeout=5).json()["lines"]
            log_text = "\n".join(logs)
            self.assertIn("remake-swap --stage render", log_text)
            self.assertIn("TELA_SWAP_MEMORY=compact+1536", log_text)
            self.assertIn("Swap 1/6", log_text)
            self.assertTrue(any(("Swap" in p or "block" in p) for p in observed_progress),
                            observed_progress)
            self.assertTrue(any("Swap 1/6" in p or "block 10/50" in p or "Swap 6/6" in p
                                for p in observed_progress + [log_text]),
                            observed_progress)
            meta = json.loads(Path(result["path"]).with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["frames"], 39)
            self.assertEqual(meta["size"], "736x1312")
            self.assertTrue(meta["audio_verified"])
            self.assertFalse(meta["identity_verified"])
            self.assertEqual(meta["params"]["frames"], 39)

            # Default HTTP payload (no explicit frames) derives 107 from the 107-frame source.
            auto_payload = dict(payload, frames=None)
            pre_auto = self.session.post(
                self.base + "/api/preview-cmd",
                json={"task": "swap", "mode": "beginner", "fresh": True, "params": auto_payload},
                timeout=10,
            ).json()
            self.assertEqual(pre_auto["conflicts"], [])
            self.assertEqual(pre_auto["effective"]["frames"], 107)
            self.assertEqual(pre_auto["effective"]["grid_frames"], 107)
            self.assertEqual(pre_auto["effective"]["duration_mode"], "preview_5s")
            self.assertIn("--frames 107", pre_auto["cmd_display"])
            auto_submit = self.session.post(self.base + "/api/generate/swap", json=auto_payload, timeout=10)
            self.assertEqual(auto_submit.status_code, 200, auto_submit.text)
            auto_item = None
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                hist = self.session.get(self.base + "/api/history?kind=swap", timeout=5).json()
                fresh = [it for it in hist["items"]
                         if it.get("id") != history_item["id"] and it.get("status") in ("done", "failed", "canceled")]
                if fresh:
                    auto_item = fresh[0]
                    break
                time.sleep(0.12)
            self.assertIsNotNone(auto_item, "auto-frames queue task did not finish")
            self.assertEqual(auto_item["status"], "done", auto_item)
            self.assertIn("107 帧", auto_item["title"])
            self.assertNotIn("39 帧", auto_item["title"])
            auto_result = auto_item["result"]
            self.assertEqual(auto_result["frames"], 107)
            self.assertEqual(auto_result["grid_frames"], 107)
            self.assertEqual(auto_result["duration"], round(107 / 24.0, 2))
            auto_meta = json.loads(Path(auto_result["path"]).with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(auto_meta["frames"], 107)
            self.assertEqual(auto_meta["grid_frames"], 107)
            self.assertFalse(auto_meta["frames_explicit"])
            self.assertIsNone(auto_meta["params"]["frames"])
            auto_capture = json.loads(self.capture.read_text(encoding="utf-8"))
            self.assertEqual(auto_capture["argv"][auto_capture["argv"].index("--frames") + 1], "107")
            self.assertEqual(auto_meta["params"]["duration_mode"], "preview_5s")
            self.assertEqual(auto_meta["params"]["start_sec"], 0.0)

            # 124-frame source from the original field report defaults to 124, not 39.
            guide124_resp = self.session.post(
                self.base + "/api/upload",
                files={"file": ("Cara 124帧.mp4",
                                json.dumps({"fake_media": {
                                    "width": 736, "height": 1312, "nb_frames": 124,
                                    "duration": 124 / 24.0, "has_audio": True,
                                }}).encode(), "video/mp4")},
                timeout=5,
            )
            self.assertEqual(guide124_resp.status_code, 200, guide124_resp.text)
            payload124 = dict(auto_payload, guide_video=guide124_resp.json()["path"])
            pre124 = self.session.post(
                self.base + "/api/preview-cmd",
                json={"task": "swap", "mode": "beginner", "fresh": True, "params": payload124},
                timeout=10,
            ).json()
            self.assertEqual(pre124["conflicts"], [])
            self.assertEqual(pre124["effective"]["frames"], 124)
            self.assertEqual(pre124["effective"]["grid_frames"], 124)
            self.assertIn("--frames 124", pre124["cmd_display"])

            # Silent guide: preflight and queue entry reject with understandable errors.
            silent_resp = self.session.post(
                self.base + "/api/upload",
                files={"file": ("Silent.mp4", json.dumps({"fake_media": dict(source_meta, has_audio=False)}).encode(), "video/mp4")},
                timeout=5,
            )
            silent = silent_resp.json()
            silent_payload = dict(payload, guide_video=silent["path"])
            bad_pre = self.session.post(
                self.base + "/api/preview-cmd",
                json={"task": "swap", "mode": "beginner", "fresh": True, "params": silent_payload},
                timeout=10,
            ).json()
            self.assertFalse(bad_pre["readiness"]["ready"])
            self.assertIn("rocm_swap_audio_missing", {c["id"] for c in bad_pre["conflicts"]})
            bad_submit = self.session.post(self.base + "/api/generate/swap", json=silent_payload, timeout=10)
            self.assertEqual(bad_submit.status_code, 400)
            self.assertIn("原声", bad_submit.json()["detail"])

            # Cancel path through HTTP: a slow simulated child is terminated and marked canceled.
            with patch.dict(os.environ, {"FAKE_TELA_SLOW": "1"}):
                slow_submit = self.session.post(self.base + "/api/generate/swap", json=payload, timeout=10)
                self.assertEqual(slow_submit.status_code, 200, slow_submit.text)
                # wait until render child is active, then cancel
                deadline = time.monotonic() + 10
                active = False
                while time.monotonic() < deadline:
                    q = self.session.get(self.base + "/api/task", timeout=5).json()
                    if q.get("running"):
                        active = True
                        break
                    time.sleep(0.05)
                self.assertTrue(active, "slow swap task never started")
                time.sleep(0.2)
                self.assertEqual(self.session.post(self.base + "/api/task/cancel", timeout=5).status_code, 200)
                canceled_item = None
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    hist = self.session.get(self.base + "/api/history?kind=swap", timeout=5).json()
                    canceled = [it for it in hist["items"] if it.get("status") == "canceled"]
                    if canceled:
                        canceled_item = canceled[0]
                        break
                    time.sleep(0.12)
                self.assertIsNotNone(canceled_item, "canceled task not recorded")
                self.assertEqual(canceled_item["status"], "canceled")
            # no leftover temp/meta files from the canceled run (one meta per completed run)
            leftovers = list((self.out_dir / "swaps").glob("*.meta.json"))
            self.assertEqual(len(leftovers), 2)
        finally:
            if old_route is not None:
                old_route.app.directory = old_route_dir
                old_route.app.all_directories = old_route_dirs
            stack.close()
            if self.server is not None:
                self.server.should_exit = True
                if getattr(self, "_thread", None):
                    self._thread.join(timeout=5)
                self.server = None


    def test_http_ref2va_and_viggle_edit_multi_engine_routes(self):
        self.swap_engines_env = "ref2va,viggle_swap,viggle_edit"
        self.scan_extra = [
            {"filename": "minimax-h3-ref2va-int4.safetensors",
             "abs_path": str(self.models_dir / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors"),
             "role": "ref2va", "precision": "int4", "compatible": True, "size_gb": 8.0},
            {"filename": "viggle-remake-edit-int4.safetensors",
             "abs_path": str(self.models_dir / "diffusion_models" / "viggle-remake-edit-int4.safetensors"),
             "role": "remake_edit", "precision": "int4", "compatible": True, "size_gb": 8.0},
        ]
        stack = ExitStack()
        old_route = old_route_dir = old_route_dirs = None
        try:
            old_route, old_route_dir, old_route_dirs = self._enter_isolated(stack)
            status = self._start()
            caps = status["env"]["doctor"]["capabilities"]
            self.assertEqual(caps["swap_engines"], ["ref2va", "viggle_swap", "viggle_edit"])
            self.assertEqual(status["models"]["swap_ready_engines"],
                             ["ref2va", "viggle_swap", "viggle_edit"])
            self.assertEqual(status["models"]["swap_declared_engines"],
                             ["ref2va", "viggle_swap", "viggle_edit"])
            for engine in ("ref2va", "viggle_swap", "viggle_edit"):
                self.assertTrue(status["models"]["swap_engine_status"][engine]["ready"], engine)
                self.assertEqual(status["models"]["swap_engine_status"][engine]["missing"], [], engine)
            self.assertTrue(status["models"]["ready_for_swap"])
            # Three-route page keeps original swap copy and no adaptation-only banners.
            frontend = self._served_frontend()
            for needle in ('id="bSwapFrames"', 'id="bSwapRocmHint"', 'id="bSwapAttnQuant"',
                           '新角色照片', '正面全身 / 半身', '原动作视频', '待编辑原视频',
                           '编辑参考图 #1', '修图后的关键帧', 'MP4 / MOV',
                           '自动匹配当前换人/编辑底座',
                           '<div class="lbl">输出帧数</div>', '<option value="auto">自动</option>',
                           '<div class="lbl">注意力精度 (attn)</div>',
                           "return '原动作视频不含音轨'"):
                self.assertIn(needle, frontend)
            for forbidden in ('stSwapRocmNote', '有声驱动视频', '待编辑有声原视频',
                              '完整单张角色设定图', '角色参考图 #1', '最多 6 张',
                              'ROCM_SWAP_ENGINE_AUTO_LABELS', 'ROCm 实验性',
                              '界面不宣称身份验证通过', 'ROCm 6步', 'ROCm 引擎默认调度',
                              '输出帧数 (5+17k)', '自动 (ck-int8-tiled)',
                              '需要 remake-swap', '请上传包含音轨的有声视频'):
                self.assertNotIn(forbidden, frontend)

            def upload(name, data, mime):
                resp = self.session.post(
                    self.base + "/api/upload",
                    files={"file": (name, data, mime)}, timeout=5,
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                return resp.json()

            role = upload("Dama 完整设定图.png", b"\x89PNG\r\n\x1a\nfakepng", "image/png")
            extra = upload("Dusk 关键帧参考.png", b"\x89PNG\r\n\x1a\nfakepng2", "image/png")
            source_meta = {
                "width": 736, "height": 1312, "nb_frames": 107,
                "duration": 107 / 24.0, "has_audio": True,
            }
            guide = upload("Cara 有声 107帧.mp4",
                           json.dumps({"fake_media": source_meta}).encode(), "video/mp4")

            base_payload = {
                "swap_engine": "viggle_swap", "checkpoint": "auto",
                "lora": "none", "lora_strength": 1.0, "extra_loras": [],
                "dit_quant": "auto", "attn_quant": "auto", "vae_dec_quant": "int8",
                "text_encoder": "", "ref_tokens": "full", "use_codecopsd": False,
                "ref_cache": "off", "pins": "", "keyframe_until": 0.9, "ref_mask": "",
                "role_image": role["path"], "extra_ref_images": [], "refmods": [],
                "guide_video": guide["path"], "role_desc": "a woman in a red dress",
                "target_desc": "", "custom_prompt": "A woman in a red dress walks with a bright smile.",
                "char_type": "realistic", "prompt_style": "concise",
                "is_turnaround": False, "keep_bg": True, "blur_mode": "none",
                "guide_mp": "auto", "duration_mode": "preview_5s", "start_sec": 0,
                "aspect": "auto", "mp": "0.98", "size": "auto",
                "sampler": "auto", "steps": 0, "cfg": 1.0, "shift": "", "knots": "",
                "spark_mode": "off", "spark_reblock_reuse": "off",
                "step_cache": "off", "window_mode": "auto", "window_frames": 141,
                "window_overlap": 39, "audio_mode": "auto", "frames": 39,
                "seed": 12345, "out_name": "",
                "upscaler": "off", "latent_upscaler": "off", "controlnet": "off",
                "dials": [], "extra_args": "", "expert_override": False,
            }

            # Legacy W02 route stays unchanged even when all three engines are declared.
            swap_pre = self.session.post(
                self.base + "/api/preview-cmd",
                json={"task": "swap", "mode": "beginner", "fresh": True, "params": base_payload},
                timeout=10,
            ).json()
            self.assertEqual(swap_pre["conflicts"], [])
            self.assertTrue(swap_pre["readiness"]["ready"], swap_pre["readiness"])
            self.assertNotIn("--swap-engine", swap_pre["cmd_display"])
            self.assertNotIn("--lora", swap_pre["cmd_display"])
            self.assertIn("remake-swap --stage check", swap_pre["cmd_display"])
            self.assertNotIn("--pins", swap_pre["cmd_display"])
            self.assertIn("Euler 6 步", swap_pre["vram_plan"]["summary"])
            self.assertEqual(swap_pre["effective"]["swap_engine"], "viggle_swap")

            routes = [
                dict(
                    engine="ref2va",
                    payload=dict(base_payload, swap_engine="ref2va",
                                 extra_ref_images=[extra["path"]],
                                 role_desc="a woman in a blue coat", custom_prompt="",
                                 pins="", keyframe_until=0.9),
                    workflow="Ref2VA Classic Swap", pins="",
                    summary_needle="Ref2VA 经典换人", log_needle="ROCm Ref2VA 经典换人",
                    fit_exact=False, schedule="Pika Flex 6 步 LCM", sampler="lcm", steps=6,
                ),
                dict(
                    engine="viggle_edit",
                    payload=dict(base_payload, swap_engine="viggle_edit",
                                 extra_ref_images=[extra["path"]],
                                 role_desc="",
                                 custom_prompt="Remove the wind turbine while keeping the sky and camera motion.",
                                 pins="0,none", keyframe_until=0.9),
                    workflow="Viggle Remake Edit", pins="0,none",
                    summary_needle="Viggle Remake Edit", log_needle="ROCm Viggle Edit",
                    fit_exact=True, schedule="引擎默认调度", sampler="", steps=0,
                ),
            ]
            for route in routes:
                engine = route["engine"]
                payload = route["payload"]
                with self.subTest(engine=engine):
                    pre = self.session.post(
                        self.base + "/api/preview-cmd",
                        json={"task": "swap", "mode": "pro", "fresh": True, "params": payload},
                        timeout=10,
                    ).json()
                    self.assertEqual(pre["conflicts"], [], pre)
                    self.assertTrue(pre["readiness"]["ready"], pre["readiness"])
                    display = pre["cmd_display"]
                    self.assertIn("remake-swap --stage check", display)
                    self.assertIn(f"--swap-engine {engine}", display)
                    self.assertIn("--size 736x1312", display)
                    self.assertIn("--frames 39", display)
                    if route["fit_exact"]:
                        self.assertIn("--fit exact", display)
                    else:
                        self.assertNotIn("--fit", display)
                    if engine == "ref2va":
                        self.assertIn("--lora", display)
                        self.assertIn(Path(self.pika_lora).name, display)
                    else:
                        self.assertNotIn("--lora", display)
                    self.assertIn("--seed 12345", display)
                    self.assertIn("--quant attn=ck-int8-tiled", display)
                    self.assertIn("--guide-mp 0.28", display)
                    self.assertIn(Path(role["path"]).name, display)
                    self.assertIn(Path(extra["path"]).name, display)
                    for forbidden in ("--steps", "--cfg", "--sampler", "--knots", "--keyframe-until"):
                        self.assertNotIn(forbidden, display)
                    if route["pins"]:
                        self.assertIn(f"--pins {route['pins']}", display)
                    else:
                        self.assertNotIn("--pins", display)
                    eff = pre["effective"]
                    self.assertEqual(eff["swap_engine"], engine)
                    self.assertEqual(eff["swap_cli"], "remake-swap")
                    self.assertEqual(eff["rocm_workflow"], route["workflow"])
                    self.assertEqual(eff["pins"], route["pins"])
                    self.assertEqual(eff["frames"], 39)
                    self.assertEqual(eff["size"], "736x1312")
                    self.assertEqual(eff["sampler"], route["sampler"])
                    self.assertEqual(eff["steps"], route["steps"])
                    self.assertEqual(len(eff["ref_images"]), 2)
                    self.assertIn(route["summary_needle"], pre["vram_plan"]["summary"])
                    self.assertIn(route["schedule"], pre["vram_plan"]["summary"])
                    self.assertNotIn("Euler 6 步", pre["vram_plan"]["summary"])

                    capture_path = self.root / f"capture_{engine}.json"
                    with patch.dict(os.environ, {"FAKE_TELA_CAPTURE": str(capture_path)}):
                        submit = self.session.post(self.base + "/api/generate/swap", json=payload, timeout=10)
                        self.assertEqual(submit.status_code, 200, submit.text)
                        self.assertTrue(submit.json()["ok"])
                        history_item = None
                        deadline = time.monotonic() + 20
                        while time.monotonic() < deadline:
                            hist = self.session.get(self.base + "/api/history?kind=swap", timeout=5).json()
                            done = [it for it in hist["items"]
                                    if it.get("status") == "done"
                                    and (it.get("result") or {}).get("swap_engine") == engine]
                            if done:
                                history_item = done[0]
                                break
                            time.sleep(0.12)
                    self.assertIsNotNone(history_item, f"{engine} task did not finish")
                    result = history_item["result"]
                    self.assertEqual(result["swap_engine"], engine)
                    self.assertEqual(result["rocm_workflow"], route["workflow"])
                    self.assertEqual(result["pins"], route["pins"])
                    self.assertEqual(result["frames"], 39)
                    self.assertEqual(result["size"], "736x1312")
                    self.assertTrue(result["rocm_swap"])
                    self.assertTrue(result["audio_verified"])
                    self.assertFalse(result["identity_verified"])
                    out_video = self.session.get(self.base + result["url"], timeout=5)
                    self.assertEqual(out_video.status_code, 200)
                    self.assertIn(b"fake_media", out_video.content)
                    self.assertEqual(self.session.get(self.base + result["orig_url"], timeout=5).status_code, 200)
                    meta = json.loads(Path(result["path"]).with_suffix(".meta.json").read_text(encoding="utf-8"))
                    self.assertEqual(meta["swap_engine"], engine)
                    self.assertEqual(meta["rocm_workflow"], route["workflow"])
                    self.assertEqual(meta["pins"], route["pins"])
                    self.assertEqual(meta["lora"], "pika_h3_flex_ref2va_v1_bf16.safetensors" if engine == "ref2va" else "none")
                    self.assertEqual(meta["params"]["swap_engine"], engine)
                    self.assertFalse(meta["identity_verified"])

                    capture = json.loads(capture_path.read_text(encoding="utf-8"))
                    self.assertEqual(capture["stage"], "render")
                    argv = capture["argv"]
                    self.assertEqual(argv[0], "remake-swap")
                    self.assertEqual(argv[argv.index("--swap-engine") + 1], engine)
                    self.assertEqual(argv[argv.index("--stage") + 1], "render")
                    self.assertEqual([argv[i + 1] for i, x in enumerate(argv) if x == "--ref"],
                                     [role["path"], extra["path"]])
                    self.assertEqual(argv[argv.index("--size") + 1], "736x1312")
                    self.assertEqual(argv[argv.index("--frames") + 1], "39")
                    if route["fit_exact"]:
                        self.assertEqual(argv[argv.index("--fit") + 1], "exact")
                    else:
                        self.assertNotIn("--fit", argv)
                    if engine == "ref2va":
                        self.assertEqual(argv[argv.index("--lora") + 1], str(self.pika_lora))
                    else:
                        self.assertNotIn("--lora", argv)
                    self.assertEqual(argv[argv.index("--seed") + 1], "12345")
                    self.assertEqual(argv[argv.index("--quant") + 1], "attn=ck-int8-tiled")
                    self.assertEqual(argv[argv.index("--guide-mp") + 1], "0.28")
                    if route["pins"]:
                        self.assertEqual(argv[argv.index("--pins") + 1], route["pins"])
                    else:
                        self.assertNotIn("--pins", argv)
                    self.assertNotIn("--keyframe-until", argv)
                    for flag in ("--steps", "--cfg", "--sampler", "--knots"):
                        self.assertNotIn(flag, argv)
                    self.assertEqual(capture["env"]["TELA_SWAP_MEMORY"], "compact+1536")
                    self.assertEqual(capture["env"]["TELA_VIDEO_CHUNK"], "auto")
                    self.assertEqual(capture["env"]["TELA_VIDEO_GEMM"], "rank4x4")
                    logs = self.session.get(self.base + "/api/logs/full", timeout=5).json()["lines"]
                    log_text = "\n".join(logs)
                    self.assertIn(route["log_needle"], log_text)
                    self.assertIn("remake-swap --stage render", log_text)

            # Edit pins are validated before queue entry; no task is created on conflict.
            bad_edit = dict(routes[1]["payload"], pins="0,999")
            bad_pre = self.session.post(
                self.base + "/api/preview-cmd",
                json={"task": "swap", "mode": "pro", "fresh": True, "params": bad_edit},
                timeout=10,
            ).json()
            self.assertFalse(bad_pre["readiness"]["ready"])
            self.assertIn("pins_out_of_range", {c["id"] for c in bad_pre["conflicts"]})
            bad_submit = self.session.post(self.base + "/api/generate/swap", json=bad_edit, timeout=10)
            self.assertEqual(bad_submit.status_code, 400)
            self.assertIn("帧", bad_submit.json()["detail"])
            # Unsupported per-mode parameter is rejected clearly instead of falling back.
            bad_engine = dict(routes[0]["payload"], swap_engine="unknown_engine")
            bad_engine_pre = self.session.post(
                self.base + "/api/preview-cmd",
                json={"task": "swap", "mode": "pro", "fresh": True, "params": bad_engine},
                timeout=10,
            ).json()
            self.assertFalse(bad_engine_pre["readiness"]["ready"])
            self.assertIn("rocm_swap_engine", {c["id"] for c in bad_engine_pre["conflicts"]})
        finally:
            if old_route is not None:
                old_route.app.directory = old_route_dir
                old_route.app.all_directories = old_route_dirs
            stack.close()
            if self.server is not None:
                self.server.should_exit = True
                if getattr(self, "_thread", None):
                    self._thread.join(timeout=5)
                self.server = None


if __name__ == "__main__":
    unittest.main()
