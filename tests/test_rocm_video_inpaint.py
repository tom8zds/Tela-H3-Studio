"""Offline unit tests for Studio's ROCm Video Inpaint compiler, capability gate and worker."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import app as studio


def _canvas_meta(**overrides):
    meta = {
        "probed": True, "width": 256, "height": 192, "fps": 24.0,
        "duration": 1.0, "video_duration": 1.0, "nb_frames": 24,
        "has_audio": True, "audio_channels": 2,
        "video_start": 0.0, "audio_start": 0.0,
        "stream_timestamps_checked": True,
    }
    meta.update(overrides)
    return meta


class RocmVideoInpaintCompilerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rocm inpaint unit-")
        self.root = Path(self.tmp.name)
        self.canvas = self.root / "canvas clip with space.mp4"
        self.mask = self.root / "mask image with space.png"
        self.mask_video = self.root / "mask clip with space.mp4"
        self.out = self.root / "output clip with space.mp4"
        for p in (self.canvas, self.mask, self.mask_video):
            p.write_bytes(b"placeholder")
        self.models_dir = self.root / "models with space"
        self.tok_dir = self.models_dir / "text_encoders" / "qwen25_tokenizer"
        self.tok_dir.mkdir(parents=True)
        (self.tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
        (self.tok_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        self.cfg = {
            "models_dir": str(self.models_dir),
            "text_quant": "auto",
            "comfyui_fallback": False,
            "ram_budget_mode": "off",
        }
        self.doc = {
            "backend": "rocm", "hip_device_ok": True, "gpu_count": 1, "gpu_device": 0,
            "gpu_arch": "gfx1100", "vram_total_gb": 16, "tela_version": "0.1.0-rocm",
            "capabilities": {
                "video": True, "text_to_video": True, "video_audio": True,
                "video_inpaint": True, "video_inpaint_device_validated": False,
                "video_inpaint_mask_formats": ["png", "jpg", "jpeg", "webp", "video"],
                "video_inpaint_diff_diffusion": ["auto", "off"],
                "video_inpaint_audio": ["auto", "canvas", "forced", "generate", "none"],
                "video_attention": ["bf16", "bf16-wmma", "ck-int8-tiled", "ck-sol-tiled"],
            },
        }
        self.scan = {
            "available_dit": [
                {"filename": "minimax-h3-ref2va-int4.safetensors", "role": "ref2va",
                 "precision": "int4", "rocm_video_int4": True,
                 "abs_path": str(self.root / "models with space/diffusion_models/ref2va.safetensors")},
                {"filename": "minimax-h3-fl2va-int4.safetensors", "role": "fl2va",
                 "precision": "int4", "rocm_video_int4": True,
                 "abs_path": str(self.root / "models with space/diffusion_models/fl2va model.safetensors")},
            ],
            "available_text_encoders": [
                {"filename": "qwen.txt", "precision": "w4a8"},
                {"filename": "qwen3vl_int8.safetensors", "precision": "int8",
                 "abs_path": str(self.root / "models with space/text_encoders/qwen int8.safetensors")},
            ],
            "catalog": [
                {"id": "video_vae_int8", "installed": True,
                 "abs_path": str(self.root / "models with space/vae/video vae.safetensors")},
                {"id": "audio_vae_fp32", "installed": True,
                 "abs_path": str(self.root / "models with space/vae/audio vae.safetensors")},
            ],
        }
        self.probe_canvas = _canvas_meta()
        self.probe_output = None

    def tearDown(self):
        self.tmp.cleanup()

    def _probe(self, path):
        p = Path(path).resolve()
        if p == self.canvas.resolve():
            return dict(self.probe_canvas)
        if p == self.mask_video.resolve():
            return dict(self.probe_canvas, has_audio=False)
        if p == self.mask.resolve():
            return {"probed": True, "width": 256, "height": 192, "duration": 0.0,
                    "fps": 24.0, "nb_frames": 0, "has_audio": False}
        if self.probe_output is not None:
            return dict(self.probe_output)
        return {"probed": False}

    def _req(self, **overrides):
        data = {
            "prompt": "替换背景为海边", "video_submode": "inpaint",
            "canvas_path": str(self.canvas), "mask_path": str(self.mask),
            "mask_invert": False, "mask_grow": 0, "mask_feather": 0,
            "denoise": 0.85, "diff_diffusion": "off", "audio_mode": "forced",
            "aspect": "custom", "size": "256x256", "seconds": 1.0,
            "seed": 12345, "steps": 25, "shift": "6/3", "cfg": 1.0,
            "crf": 16, "pix_fmt": "yuv420p",
        }
        data.update(overrides)
        return studio.VideoGenReq(**data)

    def _plan(self, preview=False, doc=None, scan=None, req_overrides=None, cfg=None, **kwargs):
        req = self._req(**(req_overrides or {}))
        out = "outputs/videos/preview.mp4" if preview else str(self.out)
        with patch.object(studio, "scan_models_directory", return_value=scan or self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: f"/tools with space/{name}"), \
             patch.object(studio, "probe_media_file", side_effect=self._probe):
            return studio.compile_video_plan(
                req, cfg or self.cfg, doc or self.doc, out_path_str=out, is_preview=preview, **kwargs)

    def test_valid_plan_uses_engine_whitelist_and_preserves_spaces(self):
        plan = self._plan(req_overrides={
            "mask_invert": True, "mask_grow": 4, "mask_feather": 8,
            "denoise": 0.72, "audio_mode": "forced", "attn_quant": "bf16",
        })
        self.assertTrue(plan["ok"], plan["conflicts"])
        cmd = plan["cmd"]
        for flag, value in [
            ("--checkpoint", str(self.root / "models with space/diffusion_models/fl2va model.safetensors")),
            ("--text-encoder", str(self.root / "models with space/text_encoders/qwen int8.safetensors")),
            ("--video-vae", str(self.root / "models with space/vae/video vae.safetensors")),
            ("--audio-vae", str(self.root / "models with space/vae/audio vae.safetensors")),
            ("--tokenizer", str(self.tok_dir)),
            ("--canvas", str(self.canvas)),
            ("--mask", f"{self.mask}:invert:grow=4:feather=8"),
            ("--denoise", "0.72"), ("--diff-diffusion", "off"), ("--audio", "forced"),
            ("--prompt", "@prompt.txt"), ("--size", "256x256"), ("--frames", "24"),
            ("--steps", "25"), ("--shift", "6/3"), ("--cfg", "1"), ("--seed", "12345"),
            ("--sampler", "euler"), ("--crf", "16"), ("--pix-fmt", "yuv420p"),
            ("--ffmpeg", "/tools with space/ffmpeg"), ("--ffprobe", "/tools with space/ffprobe"),
            ("--quant", "attn=bf16"),
        ]:
            self.assertIn(flag, cmd, flag)
            self.assertEqual(cmd[cmd.index(flag) + 1], value, flag)
        for banned in ("--lora", "--step-cache", "--video-preset", "--knots", "--first-frame",
                       "--last-frame", "--ref", "--facefix", "--spark", "--cuda-graph",
                       "--window-frames", "--spill-dir", "--gpu-limit"):
            self.assertNotIn(banned, cmd)
        self.assertEqual(plan["effective"]["frames"], 24)
        self.assertIn(" ", cmd[cmd.index("--tokenizer") + 1])
        self.assertEqual(plan["effective"]["padded_frames"], 39)
        self.assertEqual(plan["effective"]["rocm_workflow"], "Video Inpaint")
        self.assertFalse(plan["effective"]["device_validated"])
        # No emitted value may look like a new option to the strict pair parser.
        for i, tok in enumerate(cmd):
            if tok.startswith("--") and i:
                self.assertFalse(cmd[i + 1].startswith("--") if i + 1 < len(cmd) else False, tok)

    def test_missing_tokenizer_blocks_with_readable_conflict_and_empty_cmd(self):
        scan = json.loads(json.dumps(self.scan))
        scan.pop("qwen_tokenizer_dir", None)
        empty_models = self.root / "empty models 目录"
        empty_models.mkdir()
        cfg = dict(self.cfg, models_dir=str(empty_models))
        with patch.dict(os.environ, {"TELA_TOKENIZER": ""}, clear=False):
            p = self._plan(scan=scan, cfg=cfg)
        self.assertFalse(p["ok"])
        self.assertEqual(p["cmd"], [])
        self.assertEqual(p["cmd_display"], "")
        self.assertIn("rocm_video_inpaint_tokenizer", [c["id"] for c in p["conflicts"]])
        msg = " ".join(c["message"] for c in p["conflicts"])
        self.assertIn("models/text_encoders/qwen25_tokenizer", msg)
        self.assertIn("TELA_TOKENIZER", msg)

    def test_grid_and_canvas_clamping(self):
        for seconds, expected_n, expected_g in [(1.0, 24, 39), (0.5, 12, 22)]:
            p = self._plan(req_overrides={"seconds": seconds, "size": "256x256"})
            self.assertTrue(p["ok"], p["conflicts"])
            self.assertEqual(p["effective"]["frames"], expected_n)
            self.assertEqual(p["effective"]["padded_frames"], expected_g)
        self.probe_canvas["duration"] = 0.5
        self.probe_canvas["video_duration"] = 0.5
        self.probe_canvas["nb_frames"] = 12
        p = self._plan(req_overrides={"seconds": 2.0})
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(p["effective"]["frames"], 12)
        self.assertEqual(p["effective"]["padded_frames"], 22)
        self.assertEqual(p["cmd"][p["cmd"].index("--frames") + 1], "12")
        clamped = [c for c in p["conflicts"] if c["id"] == "rocm_inpaint_frames_clamped"]
        self.assertEqual(len(clamped), 1)
        self.assertFalse(clamped[0]["hard"])

    def test_capability_gate_missing_or_wrong_arch_is_readable_and_empty_cmd(self):
        old_caps = dict(self.doc["capabilities"])
        old_caps.pop("video_inpaint")
        p = self._plan(doc=dict(self.doc, capabilities=old_caps))
        self.assertFalse(p["ok"])
        self.assertEqual(p["cmd"], [])
        self.assertTrue(any("video_inpaint" in c["message"] for c in p["conflicts"]))
        for arch in ("gfx1030", "gfx906", ""):
            p = self._plan(doc=dict(self.doc, gpu_arch=arch))
            self.assertFalse(p["ok"])
            self.assertEqual(p["cmd"], [])
            self.assertTrue(any("gfx1100" in c["message"] for c in p["conflicts"]), arch)
        # Preview readiness blocks with the same reason.
        with patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: f"/usr/bin/{name}"), \
             patch.object(studio, "probe_media_file", side_effect=self._probe):
            res = studio._preview_render_plan(
                studio.PreviewCmdReq(task="video", mode="pro",
                                     params=self._req().model_dump()),
                self.cfg, dict(self.doc, gpu_arch="gfx1030"))
        self.assertFalse(res["readiness"]["ready"])
        self.assertTrue(any("gfx1100" in r for r in res["readiness"]["reasons"]))

    def test_unsupported_options_are_rejected_readably_without_forwarding_flags(self):
        extra = self.root / "external audio.wav"
        extra.write_bytes(b"x")
        bmp = self.root / "mask.bmp"
        bmp.write_bytes(b"x")
        png = self.root / "canvas.png"
        png.write_bytes(b"x")
        existing_out = self.root / "exists.mp4"
        existing_out.write_bytes(b"x")
        cases = [
            (dict(facefix=True), "FaceFix"),
            (dict(diff_diffusion="on"), "--diff-diffusion on"),
            (dict(diff_diffusion="auto", mask_feather=8), "软遮罩"),
            (dict(step_cache="tea"), "步间缓存"),
            (dict(lora="some.safetensors"), "LoRA"),
            (dict(rocm_video_preset="lightx-fast"), "Euler"),
            (dict(knots="1,0"), "knots"),
            (dict(sampler="lcm"), "Euler"),
            (dict(extra_args="--gpu-limit 4"), "--gpu-limit"),
            (dict(ref_image="a.png"), "ref_image"),
            (dict(first_frame="a.png"), "first_frame"),
            (dict(mask_path=str(bmp)), "遮罩"),
            (dict(mask_grow=600), "512"),
            (dict(audio_mode="custom_file", audio_file=str(extra)), "外部音轨"),
            (dict(canvas_path=str(png)), "视频"),
            (dict(out_name=""), "unused"),
        ]
        for overrides, needle in cases:
            if overrides.get("out_name") == "" and "out_name" in overrides:
                continue
            p = self._plan(req_overrides=overrides)
            self.assertFalse(p["ok"], overrides)
            self.assertTrue(any(needle in c["message"] for c in p["conflicts"]),
                            (overrides, p["conflicts"]))
            cmd = p["cmd"]
            for bad_flag in ("--facefix", "--lora", "--step-cache", "--knots", "--spark",
                             "--gpu-limit", "--first-frame", "--ref"):
                self.assertNotIn(bad_flag, cmd, overrides)
            if "--diff-diffusion" in cmd:
                self.assertNotEqual(cmd[cmd.index("--diff-diffusion") + 1], "on")
            if "--sampler" in cmd:
                self.assertEqual(cmd[cmd.index("--sampler") + 1], "euler")
        # Existing output is refused rather than overwritten.
        with patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: f"/usr/bin/{name}"), \
             patch.object(studio, "probe_media_file", side_effect=self._probe):
            p = studio.compile_video_plan(
                self._req(), self.cfg, self.doc, out_path_str=str(existing_out), is_preview=False)
        self.assertFalse(p["ok"])
        self.assertTrue(any("已存在" in c["message"] for c in p["conflicts"]))

    def test_audio_modes_audio_vae_and_sync_validation(self):
        p = self._plan(req_overrides={"audio_mode": "none"})
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(p["cmd"][p["cmd"].index("--audio") + 1], "none")
        self.assertNotIn("--audio-vae", p["cmd"])
        scan_no_audio_vae = json.loads(json.dumps(self.scan))
        scan_no_audio_vae["catalog"] = [c for c in scan_no_audio_vae["catalog"] if c["id"] != "audio_vae_fp32"]
        p = self._plan(scan=scan_no_audio_vae, req_overrides={"audio_mode": "none"})
        self.assertTrue(p["ok"], p["conflicts"])
        p = self._plan(scan=scan_no_audio_vae, req_overrides={"audio_mode": "generate"})
        self.assertFalse(p["ok"])
        self.assertTrue(any("音频" in c["message"] for c in p["conflicts"]))
        # Locking the canvas path as custom_file maps to --audio canvas.
        p = self._plan(req_overrides={"audio_mode": "custom_file", "audio_file": str(self.canvas)})
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(p["cmd"][p["cmd"].index("--audio") + 1], "canvas")
        # Silent canvas cannot be locked.
        silent = _canvas_meta(has_audio=False, audio_channels=0, audio_start=None)
        self.probe_canvas = silent
        p = self._plan(req_overrides={"audio_mode": "forced"})
        self.assertFalse(p["ok"])
        self.assertTrue(any("没有音轨" in c["message"] for c in p["conflicts"]))
        self.probe_canvas = _canvas_meta()
        for bad_meta, needle in [
            (dict(audio_channels=6), "单声道或双声道"),
            (dict(video_start=0.0, audio_start=0.05), "1 毫秒"),
            (dict(video_start=None, audio_start=0.0), "时间戳"),
        ]:
            self.probe_canvas = _canvas_meta(**bad_meta)
            p = self._plan(req_overrides={"audio_mode": "auto"})
            self.assertFalse(p["ok"], bad_meta)
            self.assertTrue(any(needle in c["message"] for c in p["conflicts"]), bad_meta)

    def test_cfg_prompt_negative_and_mask_modifiers(self):
        p = self._plan(req_overrides={"cfg": 2.0, "prompt_neg": "模糊"})
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(p["cmd"][p["cmd"].index("--cfg") + 1], "2")
        self.assertEqual(p["cmd"][p["cmd"].index("--prompt-neg") + 1], "@negative.txt")
        p = self._plan(req_overrides={"cfg": 2.0, "prompt_neg": ""})
        self.assertFalse(p["ok"])
        self.assertTrue(any("负向提示词" in c["message"] for c in p["conflicts"]))
        p = self._plan(req_overrides={"cfg": 1.0, "prompt_neg": "模糊"})
        self.assertFalse(p["ok"])
        # Soft mask: auto is rejected, explicit off is accepted; video mask needs off.
        p = self._plan(req_overrides={"mask_path": str(self.mask_video), "diff_diffusion": "auto"})
        self.assertFalse(p["ok"])
        p = self._plan(req_overrides={"mask_path": str(self.mask_video), "diff_diffusion": "off",
                                      "mask_grow": 2, "mask_feather": 3})
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(p["cmd"][p["cmd"].index("--mask") + 1],
                         f"{self.mask_video}:grow=2:feather=3")
        # Plain mask with auto is safely emitted as off (soft pixel masks are rejected by engine).
        p = self._plan(req_overrides={"diff_diffusion": "auto"})
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(p["cmd"][p["cmd"].index("--diff-diffusion") + 1], "off")
        # No mask allows auto.
        p = self._plan(req_overrides={"mask_path": "", "diff_diffusion": "auto"})
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(p["cmd"][p["cmd"].index("--diff-diffusion") + 1], "auto")
        self.assertNotIn("--mask", p["cmd"])

    def test_model_selection_and_missing_assets(self):
        p = self._plan(req_overrides={"checkpoint": "minimax-h3-ref2va-int4.safetensors"})
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(p["effective"]["ckpt_role"], "ref2va")
        for missing in ("available_dit", "available_text_encoders"):
            scan = json.loads(json.dumps(self.scan))
            scan[missing] = []
            p = self._plan(scan=scan)
            self.assertFalse(p["ok"], missing)
        for cid in ("video_vae_int8", "audio_vae_fp32"):
            scan = json.loads(json.dumps(self.scan))
            scan["catalog"] = [c for c in scan["catalog"] if c["id"] != cid]
            p = self._plan(scan=scan)
            self.assertFalse(p["ok"], cid)

    def test_status_capability_and_asset_gating(self):
        st = json.loads(json.dumps(self.scan))
        studio._rocm_image_status(st, self.doc["capabilities"], gpu_arch="gfx1100")
        self.assertTrue(st["rocm_video_inpaint_supported"])
        self.assertTrue(st["rocm_video_inpaint_ready"])
        self.assertTrue(st["rocm_video_inpaint_audio_vae_ready"])
        self.assertEqual(st["rocm_video_inpaint_missing"], [])
        st2 = json.loads(json.dumps(self.scan))
        st2["available_dit"] = []
        studio._rocm_image_status(st2, self.doc["capabilities"], gpu_arch="gfx1100")
        self.assertFalse(st2["rocm_video_inpaint_ready"])
        self.assertIn("video_dit_int4", st2["rocm_video_inpaint_missing"])
        for caps, arch in [
            ({k: v for k, v in self.doc["capabilities"].items() if k != "video_inpaint"}, "gfx1100"),
            (self.doc["capabilities"], "gfx1030"),
        ]:
            st3 = json.loads(json.dumps(self.scan))
            studio._rocm_image_status(st3, caps, gpu_arch=arch)
            self.assertFalse(st3["rocm_video_inpaint_supported"])
            self.assertFalse(st3["rocm_video_inpaint_ready"])

    def test_worker_executes_plan_writes_meta_and_cleans_up_on_failure(self):
        self.probe_output = {
            "probed": True, "width": 256, "height": 256, "fps": 24.0,
            "duration": 1.0, "nb_frames": 24, "has_audio": True,
        }
        req = self._req(seconds=1.0, audio_mode="forced")
        captured = {}

        def fake_render(cmd, *, env, capture_tela_hud, video_profile):
            captured["cmd"] = cmd
            captured["env"] = dict(env)
            out_p = Path(cmd[cmd.index("-o") + 1])
            out_p.write_bytes(b"fake mp4 bytes")
            return 0

        with tempfile.TemporaryDirectory() as out_root, \
             patch.object(studio, "OUTPUT_DIR", Path(out_root)), \
             patch.object(studio, "_safe_tela_io_dir", return_value=Path(out_root)), \
             patch.object(studio, "_refresh_doc_if_queued_stale", return_value=self.doc), \
             patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: f"/tools/{name}"), \
             patch.object(studio, "probe_media_file", side_effect=self._probe), \
             patch.object(studio.TASKS, "run_cmd", side_effect=fake_render), \
             patch.object(studio.TASKS, "log"), \
             patch.object(studio.TASKS, "last_tela_error", return_value=""), \
             patch.object(studio, "_record_last_run"):
            (Path(out_root) / "videos").mkdir()
            result = studio._worker_gen_video(req, self.cfg, self.doc)
            out_path = Path(result["path"])
            self.assertTrue(out_path.is_file())
            meta = json.loads(out_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["video_submode"], "inpaint")
            self.assertEqual(meta["delivered_frames"], 24)
            self.assertEqual(meta["sampling_frames"], 39)
            self.assertEqual(meta["requested_frames"], 24)
            self.assertEqual(meta["diff_diffusion"], "off")
            self.assertEqual(meta["denoise"], 0.85)
            self.assertFalse(meta["inpaint_device_validated"])
            self.assertEqual(meta["rocm_workflow"], "Video Inpaint")
            self.assertEqual(result["seconds"], 1.0)
            self.assertEqual(captured["env"]["TELA_VIDEO_PROFILE"], "1")
            self.assertIn("--canvas", captured["cmd"])
            # Temporary inpaint prompt files are removed.
            leftovers = list(Path(out_root).glob("*prompt.txt"))
            self.assertEqual(leftovers, [])

        # Failure path removes partial output and meta.
        def failing_render(cmd, *, env, capture_tela_hud, video_profile):
            out_p = Path(cmd[cmd.index("-o") + 1])
            out_p.write_bytes(b"partial")
            return 1

        with tempfile.TemporaryDirectory() as out_root, \
             patch.object(studio, "OUTPUT_DIR", Path(out_root)), \
             patch.object(studio, "_safe_tela_io_dir", return_value=Path(out_root)), \
             patch.object(studio, "_refresh_doc_if_queued_stale", return_value=self.doc), \
             patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: f"/tools/{name}"), \
             patch.object(studio, "probe_media_file", side_effect=self._probe), \
             patch.object(studio.TASKS, "run_cmd", side_effect=failing_render), \
             patch.object(studio.TASKS, "log"), \
             patch.object(studio.TASKS, "last_tela_error", return_value="boom"), \
             patch.object(studio, "_record_last_run"):
            videos = Path(out_root) / "videos"
            videos.mkdir()
            with self.assertRaises(RuntimeError):
                studio._worker_gen_video(req, self.cfg, self.doc)
            self.assertEqual([p for p in videos.iterdir() if p.name.startswith("vid_")], [])
            self.assertEqual(list(Path(out_root).glob("*prompt.txt")), [])


if __name__ == "__main__":
    unittest.main()
