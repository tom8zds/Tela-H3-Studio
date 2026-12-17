"""Integration tests for the combined ROCm batch candidate.

Three independently developed feature branches (chained video upscale,
RelayVSR still-image upscale, video inpaint FaceFix) all touch the same
``video_upscale`` capability gate.  These tests build one engine doc and
model scan that advertise every capability at once and verify through the
standard preview / compile_plan entry points that each workflow still
compiles with the expected argv.
"""
import copy
import json
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import app as studio
from studio.compilers import rocm_pipelines as rp


def combined_video_upscale_vu():
    return {
        "available": True, "target": "video",
        "models": ["relayvsr", "seedvr2", "seedvr2-3b"],
        "aliases": ["relayvsr", "relayvsr-x2", "relayvsr-x4", "seedvr2", "seedvr2-3b"],
        "scales": [2, 4], "weights": ["int8_convrot", "bf16"],
        "quant": ["auto", "int8", "bf16"],
        "standalone": True, "chained": True,
        "chained_models": ["relayvsr", "seedvr2-3b"],
        "chained_upscalers": {"relayvsr": [2, 4], "seedvr2-3b": [2]},
        "chained_routes": ["text_to_video", "fl2va", "ref2va"],
        "chained_audio": "preserve_generated",
        "chained_intermediate_lossy": False,
        "chained_device_validated": False,
        "seedvr2_chained": True,
        "chained_generation_only_video": True,
        "image": True,
        "image_supported_models": ["relayvsr", "seedvr2"],
        "relayvsr_image": True,
        "relayvsr_image_formats": ["png", "jpg", "jpeg", "webp"],
        "relayvsr_image_modes": [2, 4],
        "relayvsr_image_modifiers": ["x2", "x4", "quant", "detail", "interval", "vae", "seed"],
        "relayvsr_image_single_frame": True,
        "relayvsr_image_no_audio": True,
        "relayvsr_image_cli": "tela render -i face.png --upscaler relayvsr -o face_2x.png",
        "relayvsr_image_device_validated": False,
        "seedvr2": True,
        "seedvr2_models": ["seedvr2-3b"],
        "seedvr2_scales": [2],
        "seedvr2_weights": ["int8_convrot", "bf16"],
        "seedvr2_quant": ["auto", "int8", "bf16"],
        "seedvr2_color_fix": ["lab", "wavelet", "adain", "off"],
        "seedvr2_7b": False,
        "seedvr2_device_validated": False,
        "seedvr2_image": True,
        "seedvr2_image_formats": ["png", "jpg", "jpeg", "webp"],
        "seedvr2_image_modes": ["x2"],
        "seedvr2_image_modifiers": ["x2", "vae", "quant", "color-fix", "tile", "tile-overlap", "noise", "seed"],
        "seedvr2_image_single_frame": True,
        "seedvr2_image_no_audio": True,
        "seedvr2_image_cli": "tela render -i face.png --upscaler seedvr2-3b -o face_2x.png",
        "seedvr2_image_device_validated": False,
        "preserve_fps": True, "preserve_audio": True, "audio_codec": "aac",
        "output_format": "mp4",
        "pix_fmt": ["yuv420p", "yuv444p"],
        "vram_budget": True, "device_validated": False,
        "cli": "tela render -i VIDEO --upscaler relayvsr -o NEW.mp4",
    }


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


class RocmBatchIntegratedTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="rocm batch integrated-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.models_dir = self.root / "models with space"
        self.media_dir = self.root / "media with space"
        self.out_dir = self.root / "output with space"
        self.tok_dir = self.models_dir / "text_encoders" / "qwen25_tokenizer"
        for d in (self.models_dir, self.media_dir, self.out_dir, self.tok_dir):
            d.mkdir(parents=True)
        (self.tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
        (self.tok_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")

        self.image = self.media_dir / "still image.png"
        self.image.write_bytes(b"fake image")
        self.video = self.media_dir / "clip with space.mp4"
        self.video.write_bytes(b"fake video")
        self.canvas = self.media_dir / "canvas clip with space.mp4"
        self.canvas.write_bytes(b"fake canvas")
        self.mask = self.media_dir / "mask image with space.png"
        self.mask.write_bytes(b"fake mask")

        self.tela = self.root / "bin dir" / "tela"
        self.tela.parent.mkdir(parents=True)
        self.tela.write_bytes(b"fake tela")

        self.ck_x2 = self.models_dir / "diffusion_models" / "relayvsr_x2_lightx2v_int8_convrot.safetensors"
        self.ck_x4 = self.models_dir / "diffusion_models" / "relayvsr_x4_lightx2v_bf16.safetensors"
        self.vae_x2 = self.models_dir / "vae" / "relayvsr_flash_vae_x2_fp32.safetensors"
        self.vae_x4 = self.models_dir / "vae" / "relayvsr_flash_vae_x4_fp32.safetensors"
        self.seed_3b = self.models_dir / "diffusion_models" / "seedvr2_3b_int8_convrot.safetensors"
        self.seed_vae = self.models_dir / "vae" / "seedvr2_ema_vae_fp16.safetensors"
        for fp in (self.ck_x2, self.ck_x4, self.vae_x2, self.vae_x4, self.seed_3b, self.seed_vae):
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(b"fake weight")

        self.cfg = {
            "models_dir": str(self.models_dir),
            "text_quant": "auto",
            "comfyui_fallback": False,
            "ram_budget_mode": "custom",
            "ram_budget_custom_gb": 24,
            "spill_dir": "/unsupported spill dir",
            "gpu_limit": 0,
        }
        caps = {
            "video": True, "text_to_video": True, "video_audio": True,
            "image_to_video": True, "video_keyframes": True,
            "reference_to_video": True, "video_reference_files": True,
            "video_attention": ["bf16", "bf16-wmma", "ck-int8-tiled", "ck-sol-tiled"],
            "video_step_cache": ["off", "tea", "taylor"],
            "video_czx15": True, "video_czx15_fast": True,
            "video_lightx2v_fl2va_8step": True, "video_lightx_fast": True,
            "video_pika_ref2va_6step": True, "video_pika_fast": True,
            "video_inpaint": True, "video_inpaint_device_validated": False,
            "video_inpaint_facefix": True,
            "video_inpaint_facefix_min_mp": 0.26,
            "video_inpaint_facefix_spatial_multiple": 32,
            "video_inpaint_facefix_explicit_megapixels": False,
            "video_inpaint_facefix_device_validated": False,
            "video_inpaint_mask_formats": ["png", "jpg", "jpeg", "webp", "video"],
            "video_inpaint_diff_diffusion": ["auto", "off"],
            "video_inpaint_audio": ["auto", "canvas", "forced", "generate", "none"],
            "video_dub": True, "video_dub_device_validated": False,
            "video_extend": {
                "supported": True, "cli": "render --extend",
                "rejected_modifiers": [], "soft": True,
            },
            "latent_upscaler": True, "latent_upscaler_device_validated": False,
            "latent_upscaler_modes": ["split", "refine", "upscale_only"],
            "latent_upscaler_weights": ["f16", "bf16", "f32"],
            "latent_upscaler_models": [
                "h3_upscaler_lms_v0.1",
                "minimax_h3_latent_upscaler_3d_conv_v1_bf16",
            ],
            "latent_upscaler_folder": "latent_upscale_models",
            "inpaint": True, "dit_quant": ["w4a8", "int8"], "upscale": False,
            "video_upscale": combined_video_upscale_vu(),
        }
        self.doc = {
            "backend": "rocm", "hip_device_ok": True, "gpu_count": 1, "gpu_device": 0,
            "gpu_arch": "gfx1100", "vram_total_gb": 16, "tela_version": "0.5.3-rocm",
            "tela_caps": {"rocm_ck_sol_tiled": True, "ram_budget": True},
            "capabilities": caps,
        }
        self.scan = {
            "available_upscalers": [
                {"filename": self.ck_x2.name, "abs_path": str(self.ck_x2), "family": "relayvsr",
                 "variant": "x2", "scale_factor": 2, "precision": "int8",
                 "supports_bf16_optout": False, "compatible": True,
                 "from_fallback": False, "folder": "diffusion_models"},
                {"filename": self.ck_x4.name, "abs_path": str(self.ck_x4), "family": "relayvsr",
                 "variant": "x4", "scale_factor": 4, "precision": "bf16",
                 "supports_bf16_optout": True, "compatible": True,
                 "from_fallback": False, "folder": "diffusion_models"},
                {"filename": self.seed_3b.name, "abs_path": str(self.seed_3b), "family": "seedvr2",
                 "variant": "3b", "scale_factor": 2, "precision": "int8",
                 "supports_bf16_optout": False, "compatible": True,
                 "from_fallback": False, "folder": "diffusion_models"},
            ],
            "available_upscaler_vaes": [
                {"filename": self.vae_x2.name, "abs_path": str(self.vae_x2),
                 "family": "relayvsr", "upscale_factor": 2, "from_fallback": False},
                {"filename": self.vae_x4.name, "abs_path": str(self.vae_x4),
                 "family": "relayvsr", "upscale_factor": 4, "from_fallback": False},
                {"filename": self.seed_vae.name, "abs_path": str(self.seed_vae),
                 "family": "seedvr2", "upscale_factor": 2, "from_fallback": False},
            ],
            "available_dit": [
                {"filename": "minimax-h3-fl2va-int4.safetensors", "role": "fl2va",
                 "precision": "int4", "rocm_video_int4": True,
                 "abs_path": str(self.models_dir / "diffusion_models" / "fl2va model.safetensors")},
                {"filename": "minimax-h3-ref2va-int4.safetensors", "role": "ref2va",
                 "precision": "int4", "rocm_video_int4": True,
                 "abs_path": str(self.models_dir / "diffusion_models" / "ref2va model.safetensors")},
            ],
            "available_text_encoders": [
                {"filename": "qwen.txt", "precision": "w4a8"},
                {"filename": "qwen3vl_int8.safetensors", "precision": "int8",
                 "abs_path": str(self.models_dir / "text_encoders" / "qwen int8.safetensors")},
            ],
            "available_image_vaes": [],
            "catalog": [
                {"id": "video_vae_int8", "installed": True,
                 "abs_path": str(self.models_dir / "vae" / "video vae.safetensors")},
                {"id": "audio_vae_fp32", "installed": True,
                 "abs_path": str(self.models_dir / "vae" / "audio vae.safetensors")},
            ],
            "available_loras": [
                {"filename": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
                 "role": "fl2va", "size_gb": 2.0},
                {"filename": "pika_h3_flex_ref2va_v1_bf16.safetensors",
                 "role": "ref2va", "size_gb": 2.0},
            ],
            "available_latent_upscalers": [
                {"filename": "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
                 "abs_path": str(self.models_dir / "latent_upscale_models" / "3d conv upscaler v1.safetensors"),
                 "size_gb": 0.6, "variant": "3d_conv_v1", "precision": "BF16"},
            ],
            "qwen_tokenizer_dir": str(self.tok_dir),
        }

    def _probe(self, path):
        p = Path(path).resolve()
        if p == self.canvas.resolve():
            return _canvas_meta()
        if p == self.mask.resolve():
            return {"probed": True, "width": 256, "height": 192, "duration": 0.0,
                    "fps": 24.0, "nb_frames": 0, "has_audio": False}
        return {"probed": False}

    def _upscale_compile(self, **kwargs):
        out = kwargs.pop("_out", None)
        data = {
            "input_path": str(self.image), "upscaler": "relayvsr", "scale": 2.0,
            "quant": "int8", "detail": 1.0, "interval": 15, "seed": -1,
        }
        data.update(kwargs)
        req = studio.UpscaleReq(**data)
        if out is None:
            out = str(self.out_dir / ("out.png" if Path(data["input_path"]).suffix.lower() in
                                      (".png", ".jpg", ".jpeg", ".webp") else "out.mp4"))
        return self._upscale_compile_req(req, out)

    def _upscale_compile_req(self, req, out_path):
        with patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda n: f"/tools with space/{n}"), \
             patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "probe_media_file", side_effect=self._probe):
            return studio.compile_upscale_plan(
                req, self.cfg, self.doc, out_path_str=out_path, is_preview=False)

    def _upscale_preview(self, params):
        with patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda n: f"/tools with space/{n}"), \
             patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "probe_media_file", side_effect=self._probe):
            return studio._preview_render_plan(
                studio.PreviewCmdReq(task="upscale", params=params), self.cfg, self.doc)

    def _video_req(self, **overrides):
        data = {
            "prompt": "一只猫", "aspect": "custom", "size": "256x256", "seconds": 1,
            "seed": 12345, "video_submode": "standard", "audio_mode": "generate",
            "steps": 25, "shift": "6/3", "cfg": 1.0, "lora": "none",
            "latent_upscaler": "off",
        }
        data.update(overrides)
        return studio.VideoGenReq(**data)

    def _video_compile(self, out_path=None, **overrides):
        req = self._video_req(**overrides)
        out = out_path or str(self.out_dir / "out.mp4")
        with patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda n: f"/tools with space/{n}"), \
             patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "probe_media_file", side_effect=self._probe):
            return studio.compile_video_plan(
                req, self.cfg, self.doc, out_path_str=out, is_preview=True)

    def _video_preview(self, **overrides):
        params = {
            "prompt": "一只猫", "aspect": "custom", "size": "256x256", "seconds": 1,
            "seed": 12345, "video_submode": "standard", "audio_mode": "generate",
            "steps": 25, "shift": "6/3", "cfg": 1.0, "lora": "none",
            "latent_upscaler": "off",
        }
        params.update(overrides)
        with patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda n: f"/tools with space/{n}"), \
             patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "probe_media_file", side_effect=self._probe):
            return studio._preview_render_plan(
                studio.PreviewCmdReq(task="video", mode="pro", params=params),
                self.cfg, self.doc)

    def _conflict_ids(self, plan):
        return {c["id"] for c in plan.get("conflicts") or []}

    def test_combined_capability_gate_and_status_ready(self):
        caps = self.doc["capabilities"]
        vu = caps["video_upscale"]
        self.assertIs(rp._rocm_video_upscale_capability(self.doc), vu)
        self.assertIsNotNone(rp._rocm_video_chained_contract(vu))
        self.assertIsNotNone(rp._rocm_relayvsr_image_contract(vu))
        self.assertIsNotNone(rp._rocm_seedvr2_image_contract(vu))
        self.assertTrue(rp._rocm_workflow_supported(caps, "upscale"))

        st = json.loads(json.dumps(self.scan))
        rp._rocm_image_status(st, caps, gpu_arch="gfx1100")
        self.assertTrue(st["rocm_video_chained_supported"], st)
        self.assertTrue(st["rocm_video_chained_ready"], st)
        self.assertEqual(st["rocm_video_chained_missing"], [])
        self.assertIn("relayvsr", st["rocm_video_chained_ready_models"])
        self.assertIn("seedvr2-3b", st["rocm_video_chained_ready_models"])
        self.assertTrue(st["rocm_seedvr2_chained"])
        self.assertTrue(st["rocm_relayvsr_image_supported"], st)
        self.assertTrue(st["rocm_relayvsr_image_ready"], st)
        self.assertEqual(st["rocm_relayvsr_image_ready_scales"], [2, 4])
        self.assertTrue(st["ready_for_relayvsr_image"])
        self.assertTrue(st["rocm_seedvr2_image_supported"], st)
        self.assertTrue(st["rocm_seedvr2_image_ready"], st)
        self.assertTrue(st["ready_for_seedvr2_3b_image"])
        self.assertTrue(st["ready_for_upscale"])
        self.assertTrue(st["ready_for_video_chained"])
        self.assertTrue(st["rocm_video_inpaint_supported"], st)
        self.assertTrue(st["rocm_video_inpaint_ready"], st)
        self.assertTrue(st["rocm_video_inpaint_facefix_supported"], st)
        self.assertTrue(st["rocm_video_inpaint_facefix_ready"], st)
        self.assertEqual(st["rocm_video_inpaint_facefix_missing"], [])

    def test_relayvsr_image_not_workflow_missing_with_chained_engine(self):
        for alias, scale in (("relayvsr", 2), ("relayvsr-x4", 4)):
            with self.subTest(alias=alias):
                params = {
                    "input_path": str(self.image), "upscaler": alias, "scale": scale,
                    "quant": "int8", "detail": 1.0, "interval": 15, "seed": -1,
                }
                preview = self._upscale_preview(params)
                self.assertNotIn("rocm_workflow_missing", self._conflict_ids(preview), preview)
                self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
                self.assertFalse(preview["has_errors"], preview["conflicts"])
                display = shlex.split(preview["cmd_display"])
                self.assertIn("--upscaler", display)
                self.assertIn("--vae", display)
                self.assertNotIn("--crf", display)
                self.assertEqual(preview["effective"]["target"], "image")
                self.assertEqual(preview["effective"]["upscaler_family"], "relayvsr")
                self.assertEqual(preview["effective"]["scale"], float(scale))

                plan = self._upscale_compile(
                    upscaler=alias, scale=float(scale),
                    _out=str(self.out_dir / f"relay image {scale}x.png"),
                )
                self.assertTrue(plan["ok"], plan["conflicts"])
                self.assertNotIn("rocm_workflow_missing", self._conflict_ids(plan))
                argv = plan["cmd"]
                self.assertIn("-i", argv)
                self.assertEqual(argv[argv.index("-i") + 1], str(self.image))
                self.assertEqual(argv.count("--upscaler"), 1)
                spec = argv[argv.index("--upscaler") + 1]
                self.assertIn(f":x{scale}", spec)
                self.assertNotIn("--crf", argv)
                self.assertNotIn("--ffmpeg", argv)
                self.assertEqual(plan["effective"]["target"], "image")
                self.assertEqual(plan["effective"]["scale"], float(scale))

    def test_seedvr2_image_preview_and_compile_plan(self):
        params = {
            "input_path": str(self.image), "upscaler": "seedvr2-3b", "scale": 2.0,
            "quant": "int8", "seed": -1,
        }
        preview = self._upscale_preview(params)
        self.assertNotIn("rocm_workflow_missing", self._conflict_ids(preview), preview)
        self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
        self.assertFalse(preview["has_errors"], preview["conflicts"])
        self.assertIn("--upscaler", preview["cmd_display"])
        self.assertEqual(preview["effective"]["upscaler_family"], "seedvr2")
        self.assertEqual(preview["effective"]["target"], "image")

        plan = self._upscale_compile(
            upscaler="seedvr2-3b", scale=2.0,
            _out=str(self.out_dir / "seedvr2 image 2x.png"),
        )
        self.assertTrue(plan["ok"], plan["conflicts"])
        argv = plan["cmd"]
        self.assertEqual(argv[argv.index("-i") + 1], str(self.image))
        spec = argv[argv.index("--upscaler") + 1]
        self.assertTrue(spec.startswith("seedvr2_3b_"), spec)
        self.assertIn(":x2", spec)
        self.assertNotIn("--crf", argv)
        self.assertEqual(plan["effective"]["target"], "image")
        self.assertEqual(plan["effective"]["upscaler_family"], "seedvr2")

    def test_relayvsr_and_seedvr2_video_preview_and_compile_plan(self):
        for upscaler in ("relayvsr", "seedvr2-3b"):
            with self.subTest(upscaler=upscaler):
                params = {
                    "input_path": str(self.video), "upscaler": upscaler, "scale": 2.0,
                    "quant": "int8", "seed": -1,
                }
                preview = self._upscale_preview(params)
                self.assertNotIn("rocm_workflow_missing", self._conflict_ids(preview), preview)
                self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
                self.assertFalse(preview["has_errors"], preview["conflicts"])
                display = shlex.split(preview["cmd_display"])
                self.assertIn("-i", display)
                self.assertIn("--upscaler", display)
                self.assertIn("--vae", display)
                self.assertTrue(preview["effective"]["rocm_video_upscale"])
                self.assertEqual(
                    preview["effective"]["upscaler_family"],
                    "seedvr2" if "seedvr2" in upscaler else "relayvsr",
                )

                plan = self._upscale_compile(
                    input_path=str(self.video), upscaler=upscaler, scale=2.0,
                    _out=str(self.out_dir / f"{upscaler} video 2x.mp4"),
                )
                self.assertTrue(plan["ok"], plan["conflicts"])
                argv = plan["cmd"]
                self.assertEqual(argv[argv.index("-i") + 1], str(self.video))
                self.assertIn("--upscaler", argv)
                self.assertIn("--vae", argv)
                self.assertTrue(plan["effective"]["rocm_video_upscale"])
                self.assertEqual(
                    plan["effective"]["upscaler_family"],
                    "seedvr2" if "seedvr2" in upscaler else "relayvsr",
                )

    def test_chained_video_relayvsr_and_seedvr2_preview_and_compile(self):
        for upscaler in ("relayvsr", "seedvr2-3b"):
            with self.subTest(upscaler=upscaler):
                preview = self._video_preview(upscaler=upscaler)
                self.assertTrue(preview["ok"], preview["conflicts"])
                self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
                self.assertIn("--upscaler", preview["cmd_display"])
                self.assertIn("--prompt", preview["cmd_display"])
                self.assertTrue(preview["effective"]["chained"])
                self.assertEqual(preview["effective"]["output_size"], "512x512")
                self.assertEqual(preview["effective"]["upscaler_family"],
                                 "seedvr2" if "seedvr2" in upscaler else "relayvsr")

                plan = self._video_compile(
                    out_path=str(self.out_dir / f"chained {upscaler}.mp4"),
                    upscaler=upscaler,
                )
                self.assertTrue(plan["ok"], plan["conflicts"])
                argv = plan["cmd"]
                self.assertIn("--upscaler", argv)
                self.assertIn("--prompt", argv)
                self.assertIn("--checkpoint", argv)
                self.assertIn("-o", argv)
                self.assertTrue(argv[argv.index("-o") + 1].endswith(".mp4"))
                spec = argv[argv.index("--upscaler") + 1]
                self.assertEqual(spec.split(":")[0].startswith("seedvr2_3b_"),
                                 "seedvr2" in upscaler, spec)
                self.assertTrue(plan["effective"]["chained"])

    def test_facefix_inpaint_preview_and_compile_plan(self):
        overrides = {
            "video_submode": "inpaint",
            "canvas_path": str(self.canvas), "mask_path": str(self.mask),
            "mask_invert": False, "mask_grow": 0, "mask_feather": 0,
            "denoise": 0.85, "diff_diffusion": "off", "audio_mode": "forced",
            "facefix": True,
        }
        preview = self._video_preview(**overrides)
        self.assertTrue(preview["ok"], preview["conflicts"])
        self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
        self.assertIn("--facefix", preview["cmd_display"])
        self.assertEqual(preview["cmd_display"].split().count("--facefix"), 1)
        self.assertIn("--canvas", preview["cmd_display"])
        self.assertIn("--mask", preview["cmd_display"])
        self.assertTrue(preview["effective"]["facefix"])

        plan = self._video_compile(
            out_path=str(self.out_dir / "facefix inpaint.mp4"), **overrides,
        )
        self.assertTrue(plan["ok"], plan["conflicts"])
        argv = plan["cmd"]
        self.assertEqual(argv.count("--facefix"), 1)
        f_idx = argv.index("--facefix")
        self.assertTrue(argv[f_idx + 1].startswith("-"))
        self.assertEqual(argv[argv.index("--canvas") + 1], str(self.canvas))
        self.assertEqual(argv[argv.index("--mask") + 1], str(self.mask))
        self.assertIn("--tokenizer", argv)
        self.assertNotIn("--megapixels", argv)
        self.assertTrue(plan["effective"]["facefix"])

    def test_plain_inpaint_and_standard_video_still_work_in_combined_engine(self):
        # FaceFix off keeps plain inpaint unchanged.
        inpaint = self._video_compile(
            out_path=str(self.out_dir / "plain inpaint.mp4"),
            video_submode="inpaint", canvas_path=str(self.canvas),
            mask_path=str(self.mask), audio_mode="forced", facefix=False,
        )
        self.assertTrue(inpaint["ok"], inpaint["conflicts"])
        self.assertNotIn("--facefix", inpaint["cmd"])
        # Standard generation without upscaler remains unaffected.
        standard = self._video_compile(out_path=str(self.out_dir / "standard.mp4"))
        self.assertTrue(standard["ok"], standard["conflicts"])
        self.assertNotIn("--upscaler", standard["cmd"])
        self.assertNotIn("--facefix", standard["cmd"])


if __name__ == "__main__":
    unittest.main()
