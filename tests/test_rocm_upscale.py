"""ROCm standalone RelayVSR video upscale: capability gates, CLI whitelist, worker argv."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import app as studio

ALLOWED_NATIVE_FLAGS = {
    "--models", "-i", "--input", "--ref", "--upscaler", "-o", "--output", "--out",
    "--vae", "--device", "--seed", "--vram-budget", "--ram-budget", "--ffmpeg",
    "--ffprobe", "--crf", "--pix-fmt",
}
SINGLE_FLAGS = {
    "-i", "--input", "--ref", "--upscaler", "-o", "--output", "--out", "--vae",
    "--device", "--seed", "--vram-budget", "--ram-budget", "--ffmpeg", "--ffprobe",
    "--crf", "--pix-fmt",
}
FORBIDDEN_FLAGS = {
    "--preview", "--preview-dir", "--spill-dir", "--gpu-limit", "--prompt", "--prompt-neg",
    "--checkpoint", "--text-encoder", "--tokenizer", "--frames", "--first", "--last",
    "--shots", "--remake", "--size", "--steps", "--cfg", "--sampler", "--audio", "--lora",
    "--quant", "--canvas", "--mask", "--denoise", "--diff-diffusion", "--video-vae",
    "--audio-vae", "--image-vae", "--latent-upscaler", "--controlnet", "--dial",
}


def validate_native_relay_argv(argv):
    """Mirror the Rust 74fac7e standalone RelayVSR parser whitelist (no execution)."""
    assert argv and argv[0]
    assert argv[1] == "render", argv[:2]
    seen = set()
    i = 2
    while i < len(argv):
        key = argv[i]
        assert key.startswith("-"), f"unexpected positional argv token: {key!r}"
        assert key in ALLOWED_NATIVE_FLAGS, f"unsupported native option: {key}"
        assert i + 1 < len(argv), f"missing value for {key}"
        val = argv[i + 1]
        assert not val.startswith("--"), f"missing value for {key}: {val!r}"
        if key in SINGLE_FLAGS:
            assert key not in seen, f"duplicate {key}"
            seen.add(key)
        if key == "--upscaler":
            tokens = val.split(":")
            base, mods = tokens[0], tokens[1:]
            for tok in mods:
                if tok in ("x2", "x4"):
                    continue
                assert "=" in tok, f"unknown upscaler modifier {tok!r}"
                mk, mv = tok.split("=", 1)
                assert mk in {"detail", "interval", "quant", "vae", "seed"}, mk
                if mk == "detail":
                    assert 0.0 <= float(mv) <= 1.0
                elif mk == "interval":
                    assert int(mv) >= 1
                elif mk == "quant":
                    assert mv in {"auto", "int8", "bf16", "fp16"}
            assert base
        elif key == "--crf":
            assert 0 <= int(val) <= 51
        elif key == "--pix-fmt":
            assert val in {"yuv420p", "yuv444p"}
        elif key == "--seed":
            assert int(val) >= 0 or val == "-1"
        elif key == "--device":
            assert int(val) >= 0
        i += 2
    assert {"-i", "--upscaler", "-o"} <= seen, seen
    out = argv[argv.index("-o") + 1]
    assert out.lower().endswith(".mp4")
    assert not (FORBIDDEN_FLAGS & set(argv))


VU = {
    "available": True,
    "target": "video",
    "models": ["relayvsr"],
    "aliases": ["relayvsr", "relayvsr-x2", "relayvsr-x4"],
    "scales": [2, 4],
    "weights": ["int8_convrot", "bf16"],
    "quant": ["auto", "int8", "bf16"],
    "standalone": True,
    "chained": False,
    "image": False,
    "seedvr2": False,
    "preserve_fps": True,
    "preserve_audio": True,
    "audio_codec": "aac",
    "output_format": "mp4",
    "pix_fmt": ["yuv420p", "yuv444p"],
    "vram_budget": True,
    "device_validated": False,
    "cli": "tela render -i VIDEO --upscaler relayvsr -o NEW.mp4",
}


class RocmUpscaleTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.models_dir = self.root / "模型 目录"
        self.models_dir.mkdir(parents=True)
        self.video_dir = self.root / "素材 目录"
        self.video_dir.mkdir(parents=True)
        self.video = self.video_dir / "clip with space.mp4"
        self.video.write_bytes(b"fake video container")
        self.out_dir = self.root / "输出 目录"
        self.out_dir.mkdir(parents=True)
        self.out_path = self.out_dir / "out with space.mp4"
        self.tela = self.root / "bin 目录" / "tela"
        self.tela.parent.mkdir(parents=True)
        self.tela.write_bytes(b"fake tela")
        self.ffmpeg = str(self.root / "工具 目录" / "ffmpeg")
        self.ffprobe = str(self.root / "工具 目录" / "ffprobe")
        self.ckpt_x2 = self.models_dir / "diffusion_models" / "relayvsr_x2_lightx2v_int8_convrot.safetensors"
        self.vae_x2 = self.root / "辅助 模型" / "relayvsr_flash_vae_x2_fp32.safetensors"
        self.ckpt_x4 = self.models_dir / "扩散 模型" / "relayvsr_x4_lightx2v_bf16.safetensors"
        self.vae_x4 = self.models_dir / "vae" / "relayvsr_flash_vae_x4_fp32.safetensors"
        self.cfg = {
            "models_dir": str(self.models_dir),
            "text_quant": "auto",
            "comfyui_fallback": False,
            "ram_budget_mode": "custom",
            "ram_budget_custom_gb": 24,
            "spill_dir": "/unsupported spill dir",
            "gpu_limit": 0,
        }
        self.doc = {
            "backend": "rocm", "hip_device_ok": True, "gpu_count": 1, "gpu_device": 1,
            "gpu_arch": "gfx1100", "vram_total_gb": 16, "tela_version": "0.1.0-rocm",
            "tela_caps": {"ram_budget": True},
            "capabilities": {"inpaint": True, "dit_quant": ["w4a8", "int8"], "upscale": False, "video_upscale": copy.deepcopy(VU)},
        }

    def tearDown(self):
        self._tmp.cleanup()

    def _scan(self, *, x2=True, x2_vae=True, x4=False, x4_vae=True, x2_bf16=False):
        upscalers = []
        if x2:
            upscalers.append({
                "filename": "relayvsr_x2_lightx2v_int8_convrot.safetensors",
                "abs_path": str(self.ckpt_x2), "family": "relayvsr", "variant": "x2",
                "scale_factor": 2, "precision": "int8", "supports_bf16_optout": False,
                "compatible": True, "from_fallback": False, "folder": "diffusion_models",
            })
        if x2 and x2_bf16:
            upscalers.append({
                "filename": "relayvsr_x2_lightx2v_bf16.safetensors",
                "abs_path": str(self.models_dir / "diffusion_models" / "relayvsr_x2_lightx2v_bf16.safetensors"),
                "family": "relayvsr", "variant": "x2", "scale_factor": 2, "precision": "bf16",
                "supports_bf16_optout": True, "compatible": True, "from_fallback": False,
                "folder": "diffusion_models",
            })
        if x4:
            upscalers.append({
                "filename": "嵌套 权重/relayvsr_x4_lightx2v_bf16.safetensors",
                "abs_path": str(self.ckpt_x4), "family": "relayvsr", "variant": "x4",
                "scale_factor": 4, "precision": "bf16", "supports_bf16_optout": True,
                "compatible": True, "from_fallback": False, "folder": "diffusion_models",
            })
        vaes = []
        if x2_vae:
            vaes.append({
                "filename": "relayvsr_flash_vae_x2_fp32.safetensors", "abs_path": str(self.vae_x2),
                "family": "relayvsr", "upscale_factor": 2, "from_fallback": True,
            })
        if x4_vae:
            vaes.append({
                "filename": "relayvsr_flash_vae_x4_fp32.safetensors", "abs_path": str(self.vae_x4),
                "family": "relayvsr", "upscale_factor": 4, "from_fallback": False,
            })
        return {
            "available_upscalers": upscalers,
            "available_upscaler_vaes": vaes,
            "available_dit": [],
            "available_text_encoders": [],
            "available_image_vaes": [],
            "catalog": [],
            "ready_for_upscale": False,
        }

    def _plan(self, scan=None, doc=None, cfg=None, out_path=None, preview=False, **kwargs):
        scan = scan if scan is not None else self._scan()
        cfg = cfg if cfg is not None else self.cfg
        req_data = {"input_path": str(self.video), "upscaler": "relayvsr", "scale": 2.0,
                    "quant": "int8", "detail": 1.0, "interval": 15, "seed": 42}
        req_data.update(kwargs)
        req = studio.UpscaleReq(**req_data)
        with patch.object(studio, "scan_models_directory", return_value=scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: self.ffmpeg if name == "ffmpeg" else self.ffprobe), \
             patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True):
            return studio.compile_upscale_plan(
                req, cfg, doc if doc is not None else self.doc,
                out_path_str=str(out_path or self.out_path), is_preview=preview,
            )

    def _conflict_ids(self, plan):
        return {c["id"] for c in plan["conflicts"]}

    def _assert_readiness_blocked(self, plan):
        self.assertFalse(studio._plan_readiness(plan, "upscale")["ready"], plan)

    def test_legacy_baseline_command_fails_native_whitelist(self):
        # Reproduction of the pre-fix ROCm request: generic upscale compiler always
        # appended --preview and emitted --spill-dir / --gpu-limit, all rejected by Rust 74fac7e.
        old_argv = [
            "tela", "render", "--device", "1", "-i", str(self.video),
            "--upscaler", "relayvsr_x2_int8_convrot.safetensors",
            "--models", str(self.models_dir), "--ram-budget", "8gb",
            "--spill-dir", "/scratch", "--preview", "on", "-o", str(self.out_path),
        ]
        with self.assertRaises(AssertionError) as ctx:
            validate_native_relay_argv(old_argv)
        self.assertIn("unsupported native option", str(ctx.exception))
        self.assertIn("--preview", old_argv)
        self.assertIn("--spill-dir", old_argv)

    def test_standard_worker_emits_only_native_relay_flags_and_preserves_spaces(self):
        scan = self._scan()
        captured = []

        def fake_run(cmd, **kwargs):
            captured.append({"cmd": list(cmd), "kwargs": kwargs})
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"upscaled mp4")
            return 0

        with tempfile.TemporaryDirectory() as root:
            out_root = Path(root)
            (out_root / "upscales").mkdir()
            req = studio.UpscaleReq(
                input_path=str(self.video), upscaler="relayvsr", scale=2.0, quant="int8",
                detail=0.75, interval=10, crf=18, pix_fmt="yuv444p", seed=42,
                out_name="result with space.mp4",
            )
            with patch.object(studio, "OUTPUT_DIR", out_root), \
                 patch.object(studio, "_safe_tela_io_dir", return_value=out_root), \
                 patch.object(studio, "_refresh_doc_if_queued_stale", return_value=self.doc), \
                 patch.object(studio, "TELA_EXE", self.tela), \
                 patch.object(studio, "scan_models_directory", return_value=scan), \
                 patch.object(studio, "find_tool", side_effect=lambda name: self.ffmpeg if name == "ffmpeg" else self.ffprobe), \
                 patch.object(studio, "probe_media_file", return_value={"probed": True, "width": 1280, "height": 720}), \
                 patch.object(studio.TASKS, "run_cmd", side_effect=fake_run), \
                 patch.object(studio.TASKS, "log"), \
                 patch.object(studio, "_record_last_run"):
                result = studio._worker_gen_upscale(req, self.cfg, self.doc)
                meta = json.loads(Path(result["path"]).with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(len(captured), 1)
        argv = captured[0]["cmd"]
        validate_native_relay_argv(argv)
        self.assertEqual(argv[0], str(self.tela))
        self.assertEqual(argv[argv.index("-i") + 1], str(self.video))
        self.assertEqual(argv[argv.index("--models") + 1], str(self.models_dir).replace("\\", "/"))
        self.assertEqual(argv[argv.index("--vae") + 1], str(self.vae_x2))
        self.assertEqual(argv[argv.index("--ffmpeg") + 1], self.ffmpeg)
        self.assertEqual(argv[argv.index("--ffprobe") + 1], self.ffprobe)
        self.assertEqual(argv[argv.index("--ram-budget") + 1], "24gb")
        self.assertEqual(argv[argv.index("--crf") + 1], "18")
        self.assertEqual(argv[argv.index("--pix-fmt") + 1], "yuv444p")
        self.assertEqual(argv[argv.index("--seed") + 1], "42")
        spec = argv[argv.index("--upscaler") + 1]
        self.assertTrue(spec.startswith("relayvsr_x2_lightx2v_int8_convrot.safetensors:x2:"), spec)
        self.assertIn("detail=0.75", spec)
        self.assertIn("interval=10", spec)
        self.assertNotIn("vae=", spec)
        self.assertNotIn("--spill-dir", argv)
        self.assertNotIn("--preview", argv)
        self.assertFalse(FORBIDDEN_FLAGS & set(argv))
        self.assertTrue(Path(result["path"]).name.startswith("result with space"))
        self.assertEqual(meta["kind"], "upscale")
        self.assertEqual(meta["upscaler_family"], "relayvsr")
        self.assertEqual(meta["params"]["detail"], 0.75)
        self.assertEqual(meta["seed"], 42)

    def test_preview_cmd_is_clean_and_ready(self):
        scan = self._scan()
        with patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "find_tool", side_effect=lambda name: self.ffmpeg if name == "ffmpeg" else self.ffprobe), \
             patch.object(studio, "scan_models_directory", return_value=scan):
            plan = studio._preview_render_plan(
                studio.PreviewCmdReq(task="upscale", params={
                    "input_path": str(self.video), "upscaler": "relayvsr", "scale": 2,
                }), self.cfg, self.doc,
            )
        self.assertTrue(plan["readiness"]["ready"], plan)
        self.assertFalse(plan["has_errors"], plan["conflicts"])
        for forbidden in ("--preview", "--spill-dir", "--gpu-limit", "--prompt", "--checkpoint"):
            self.assertNotIn(forbidden, plan["cmd_display"])
        self.assertIn("--upscaler", plan["cmd_display"])
        self.assertIn("RelayVSR", plan["vram_plan"]["summary"])

    def test_legacy_engine_and_legacy_upscale_flag_are_rejected(self):
        legacy_doc = copy.deepcopy(self.doc)
        legacy_doc["capabilities"] = {"inpaint": True, "dit_quant": ["w4a8", "int8"], "upscale": True}
        scan = self._scan(x4=True)
        with patch.object(studio, "find_tool", side_effect=lambda name: self.ffmpeg if name == "ffmpeg" else self.ffprobe), \
             patch.object(studio, "scan_models_directory", return_value=scan):
            plan = self._plan(scan=scan, doc=legacy_doc)
            preview = studio._preview_render_plan(
                studio.PreviewCmdReq(task="upscale", params={"input_path": str(self.video)}),
                self.cfg, legacy_doc,
            )
            with self.assertRaises(studio.HTTPException):
                studio._enqueue_render_batch("upscale", studio.UpscaleReq(input_path=str(self.video)), self.cfg, legacy_doc, source="mcp")
        self.assertEqual(self._conflict_ids(plan), {"rocm_workflow_missing"})
        self._assert_readiness_blocked(plan)
        self.assertEqual(preview["conflicts"][0]["id"], "rocm_workflow_missing")
        self.assertFalse(preview["readiness"]["ready"])
        self.assertIn("video_upscale", preview["conflicts"][0]["message"])
        self.assertEqual(plan["cmd"], [])
        studio._rocm_image_status(scan, legacy_doc["capabilities"])
        self.assertFalse(scan["ready_for_upscale"])
        self.assertEqual(scan["rocm_upscale_ready_scales"], [])
        for malformed in (
            {"available": False}, {"target": "image"}, {"standalone": False},
            {"chained": True}, {"image": True}, {"seedvr2": True},
            {"models": ["seedvr2"]},
        ):
            bad_doc = copy.deepcopy(self.doc)
            bad_doc["capabilities"]["video_upscale"].update(malformed)
            p = self._plan(scan=scan, doc=bad_doc)
            self.assertEqual(self._conflict_ids(p), {"rocm_workflow_missing"}, malformed)

    def test_missing_model_vae_and_scale_conflicts(self):
        no_ckpt = self._plan(scan=self._scan(x2=False))
        self.assertIn("upscaler_ckpt_missing", self._conflict_ids(no_ckpt))
        self._assert_readiness_blocked(no_ckpt)
        no_vae = self._plan(scan=self._scan(x2_vae=False))
        self.assertIn("upscaler_vae_missing", self._conflict_ids(no_vae))
        self._assert_readiness_blocked(no_vae)
        for bad_scale in (1, 3, 8):
            p = self._plan(scale=bad_scale)
            self.assertIn("rocm_video_upscale_scale", self._conflict_ids(p))
        x2_scale4 = self._plan(upscaler="relayvsr-x2", scale=4)
        self.assertIn("rocm_video_upscale_scale", self._conflict_ids(x2_scale4))
        x4_scale2 = self._plan(upscaler="relayvsr-x4", scale=2, scan=self._scan(x4=True))
        self.assertIn("rocm_video_upscale_scale", self._conflict_ids(x4_scale2))
        with self.assertRaises(RuntimeError):
            studio._raise_if_plan_blocked(no_ckpt)

    def test_x4_requires_declared_scale_weight_and_vae(self):
        full_scan = self._scan(x4=True)
        plan = self._plan(scan=full_scan, upscaler="relayvsr-x4", scale=4, quant="bf16")
        self.assertTrue(plan["ok"], plan["conflicts"])
        validate_native_relay_argv(plan["cmd"])
        self.assertEqual(plan["effective"]["scale"], 4.0)
        self.assertTrue(plan["cmd"][plan["cmd"].index("--upscaler") + 1].endswith("relayvsr_x4_lightx2v_bf16.safetensors:x4:quant=bf16"))
        self.assertIn("quant=bf16", plan["cmd"][plan["cmd"].index("--upscaler") + 1])
        self.assertEqual(plan["cmd"][plan["cmd"].index("--vae") + 1], "relayvsr_flash_vae_x4_fp32.safetensors")
        studio._rocm_image_status(full_scan, self.doc["capabilities"])
        self.assertEqual(full_scan["rocm_upscale_ready_scales"], [2, 4])
        self.assertTrue(full_scan["ready_for_upscale"])

        # Capability declares only 2x even if weights are installed.
        doc_scales2 = copy.deepcopy(self.doc)
        doc_scales2["capabilities"]["video_upscale"]["scales"] = [2]
        p_scale = self._plan(scan=full_scan, doc=doc_scales2, upscaler="relayvsr-x4", scale=4)
        self.assertIn("rocm_video_upscale_scale", self._conflict_ids(p_scale))
        self._assert_readiness_blocked(p_scale)

        # No x4 main weight: x4 is blocked and readiness does not advertise it.
        no_x4_scan = self._scan(x2=True, x4=False)
        p_no_x4 = self._plan(scan=no_x4_scan, upscaler="relayvsr-x4", scale=4)
        self.assertIn("upscaler_ckpt_missing", self._conflict_ids(p_no_x4))
        studio._rocm_image_status(no_x4_scan, self.doc["capabilities"])
        self.assertEqual(no_x4_scan["rocm_upscale_ready_scales"], [2])
        self.assertNotIn(4, no_x4_scan["rocm_upscale_ready_scales"])
        self.assertIn("RelayVSR ×4", next(c["message"] for c in p_no_x4["conflicts"] if c["id"] == "upscaler_ckpt_missing"))

        # x4 weight without x4 VAE is rejected.
        no_x4_vae = self._plan(scan=self._scan(x4=True, x4_vae=False), upscaler="relayvsr-x4", scale=4)
        self.assertIn("upscaler_vae_missing", self._conflict_ids(no_x4_vae))
        self._assert_readiness_blocked(no_x4_vae)

    def test_explicit_conflicts_are_readable_and_blocked(self):
        cases = [
            (dict(upscaler="seedvr2-3b"), "rocm_video_upscale_engine"),
            (dict(input_path=str(self.root / "image.png")), "rocm_video_upscale_input"),
            (dict(extra_args="--preview on"), "rocm_video_upscale_extra"),
            (dict(extra_args="--prompt hello"), "rocm_video_upscale_extra"),
            (dict(extra_args="--checkpoint other.safetensors"), "rocm_video_upscale_extra"),
            (dict(extra_args="--spill-dir /tmp/x"), "rocm_video_upscale_extra"),
            (dict(extra_args="--gpu-limit 50%"), "rocm_video_upscale_extra"),
            (dict(color_fix="wavelet"), "rocm_video_upscale_seedvr2"),
            (dict(overlap=0), "rocm_video_upscale_seedvr2"),
            (dict(detail=1.5), "rocm_video_upscale_detail"),
            (dict(interval=0), "rocm_video_upscale_interval"),
            (dict(crf=52), "rocm_video_upscale_format"),
            (dict(pix_fmt="yuv422p"), "rocm_video_upscale_format"),
            (dict(seed=-2), "rocm_video_upscale_seed"),
            (dict(gpu_limit=75), "rocm_video_upscale_gpu_limit"),
            (dict(quant="bf16"), "upscaler_prequant_no_bf16"),
        ]
        for kwargs, cid in cases:
            with self.subTest(cid=cid, kwargs=kwargs):
                plan = self._plan(**kwargs)
                self.assertIn(cid, self._conflict_ids(plan), plan["conflicts"])
                self.assertFalse(plan["ok"])
                self._assert_readiness_blocked(plan)
                hit = next(c for c in plan["conflicts"] if c["id"] == cid)
                self.assertTrue(hit["message"].strip())
                with self.assertRaises(RuntimeError):
                    studio._raise_if_plan_blocked(plan)
        extra_plan = self._plan(extra_args="--preview on")
        msg = next(c["message"] for c in extra_plan["conflicts"] if c["id"] == "rocm_video_upscale_extra")
        self.assertIn("--preview on", msg)
        out_bad = self._plan(out_path=self.root / "out.avi")
        self.assertIn("rocm_video_upscale_output", self._conflict_ids(out_bad))
        same = self._plan(out_path=self.video)
        self.assertIn("rocm_video_upscale_output", self._conflict_ids(same))
        no_ff = None
        with patch.object(studio, "scan_models_directory", return_value=self._scan()), \
             patch.object(studio, "find_tool", return_value=""), \
             patch.object(studio, "TELA_EXE", self.tela):
            no_ff = studio.compile_upscale_plan(
                studio.UpscaleReq(input_path=str(self.video)), self.cfg, self.doc,
                out_path_str=str(self.out_path),
            )
        self.assertTrue({"rocm_video_upscale_ffmpeg", "rocm_video_upscale_ffprobe"} <= self._conflict_ids(no_ff))

    def test_bf16_weight_and_optional_flags(self):
        scan = self._scan(x2_bf16=True)
        plan = self._plan(scan=scan, upscaler="relayvsr_x2_lightx2v_bf16.safetensors", quant="bf16")
        self.assertTrue(plan["ok"], plan["conflicts"])
        spec = plan["cmd"][plan["cmd"].index("--upscaler") + 1]
        self.assertTrue(spec.endswith("relayvsr_x2_lightx2v_bf16.safetensors:x2:quant=bf16"))
        self.assertNotIn("--spill-dir", plan["cmd"])
        self.assertIn("--ram-budget", plan["cmd"])
        self.assertNotIn("--vram-budget", plan["cmd"])
        cfg_vram = dict(self.cfg, vram_budget_mode="custom", vram_budget_custom_gb=8)
        p_vram = self._plan(scan=scan, cfg=cfg_vram)
        self.assertTrue(p_vram["ok"], p_vram["conflicts"])
        self.assertEqual(p_vram["cmd"][p_vram["cmd"].index("--vram-budget") + 1], "8gb")
        validate_native_relay_argv(p_vram["cmd"])
        # Missing fallback roots omit --models like other compilers.
        doc_fb = copy.deepcopy(self.doc)
        fb_dir = self.root / "comfy fallback"
        fb_dir.mkdir()
        doc_fb["models_roots"] = [{"path": str(fb_dir), "exists": True, "source": "comfyui"}]
        cfg_fb = dict(self.cfg, comfyui_fallback=True)
        p_fb = self._plan(scan=self._scan(x2_vae=True), doc=doc_fb, cfg=cfg_fb)
        self.assertNotIn("--models", p_fb["cmd"])

    def test_image_and_chained_limits_preserved(self):
        # ROCm image never chains RelayVSR, even when video_upscale is declared.
        img_doc = copy.deepcopy(self.doc)
        img_doc["capabilities"].update({"inpaint": True, "dit_quant": ["w4a8", "int8"]})
        scan = {
            "available_dit": [
                {"filename": "h3_image_int8.safetensors", "role": "image", "precision": "int8", "compatible": True},
            ],
            "available_text_encoders": [{"filename": "qwen_int8.safetensors", "precision": "int8"}],
            "available_image_vaes": [{"filename": "image_vae_2d.safetensors"}],
            "available_loras": [], "catalog": [], "available_upscalers": self._scan()["available_upscalers"],
            "available_upscaler_vaes": self._scan()["available_upscaler_vaes"],
        }
        with patch.object(studio, "scan_models_directory", return_value=scan):
            img_plan = studio.compile_image_plan(
                studio.ImageGenReq(prompt="x", aspect="custom", size="512x512", upscaler="relayvsr"),
                self.cfg, img_doc,
            )
        self.assertIn("rocm_image_upscale", self._conflict_ids(img_plan))
        self.assertFalse(studio._plan_readiness(img_plan, "image")["ready"])
        with self.assertRaises(RuntimeError):
            studio._raise_if_plan_blocked(img_plan)

        # ROCm video still rejects chained upscaler.
        video_doc = copy.deepcopy(self.doc)
        video_doc["capabilities"].update({"video": True, "text_to_video": True, "video_audio": True})
        video_scan = {
            "available_dit": [{"filename": "fl2va", "role": "fl2va", "precision": "int4", "rocm_video_int4": True}],
            "available_text_encoders": [{"filename": "int8", "precision": "int8"}],
            "catalog": [{"id": "video_vae_int8", "installed": True}, {"id": "audio_vae_fp32", "installed": True}],
        }
        with patch.object(studio, "scan_models_directory", return_value=video_scan), \
             patch.object(studio, "find_tool", return_value=self.ffmpeg):
            vid_plan = studio.compile_video_plan(
                studio.VideoGenReq(prompt="x", aspect="custom", size="256x256", seconds=1, upscaler="relayvsr"),
                self.cfg, video_doc, is_preview=True,
            )
        self.assertIn("rocm_video_post", self._conflict_ids(vid_plan))
        self.assertNotIn("--upscaler", vid_plan["cmd"])

    def test_cuda_standalone_upscale_keeps_preview_and_spill_dir(self):
        cuda_doc = {
            "backend": "cuda", "gpu_cc": 86, "gpu_count": 1, "gpu_device": 0,
            "vram_total_gb": 24, "tela_version": "0.5.20",
            "tela_caps": {"upscaler": True, "relayvsr_x4": True, "ram_budget": True, "spill_dir": True},
            "capabilities": {},
        }
        cuda_scan = {
            "available_upscalers": [{
                "filename": "relayvsr_x2_int8_convrot.safetensors",
                "abs_path": str(self.ckpt_x2), "family": "relayvsr", "variant": "x2",
                "scale_factor": 2, "precision": "int8", "supports_bf16_optout": False,
                "compatible": True, "from_fallback": False, "folder": "diffusion_models",
            }],
            "available_upscaler_vaes": [{
                "filename": "relayvsr_flash_vae_x2_fp32.safetensors",
                "abs_path": str(self.vae_x2), "family": "relayvsr", "upscale_factor": 2,
                "from_fallback": False,
            }],
        }
        cfg = {
            "models_dir": str(self.models_dir), "text_quant": "auto", "comfyui_fallback": False,
            "spill_dir": "/cuda spill", "ram_budget_mode": "custom", "ram_budget_custom_gb": 24,
        }
        with patch.object(studio, "scan_models_directory", return_value=cuda_scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: self.ffmpeg if name == "ffmpeg" else self.ffprobe):
            plan = studio.compile_upscale_plan(
                studio.UpscaleReq(input_path=str(self.video), upscaler="relayvsr", scale=2),
                cfg, cuda_doc, out_path_str=str(self.out_path),
            )
        self.assertFalse(plan["has_errors"], plan["conflicts"])
        self.assertIn("--preview", plan["cmd"])
        self.assertIn("--spill-dir", plan["cmd"])
        self.assertNotIn(":x2", plan["cmd"][plan["cmd"].index("--upscaler") + 1])


if __name__ == "__main__":
    unittest.main()
