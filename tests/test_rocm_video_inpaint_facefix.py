"""Offline unit tests for ROCm Video Inpaint FaceFix compiler, gates, preview and worker."""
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


class RocmVideoInpaintFacefixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rocm inpaint facefix unit-")
        self.root = Path(self.tmp.name)
        self.canvas = self.root / "canvas clip with space.mp4"
        self.mask = self.root / "mask image with space.png"
        self.mask_video = self.root / "mask clip with space.mp4"
        self.out = self.root / "output clip with space.mp4"
        for p in (self.canvas, self.mask, self.mask_video):
            p.write_bytes(b"placeholder")
        self.tela = self.root / "bin dir" / "tela"
        self.tela.parent.mkdir(parents=True)
        self.tela.write_bytes(b"fake tela")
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
                "video_inpaint_facefix": True,
                "video_inpaint_facefix_min_mp": 0.26,
                "video_inpaint_facefix_spatial_multiple": 32,
                "video_inpaint_facefix_explicit_megapixels": False,
                "video_inpaint_facefix_device_validated": False,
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
            "qwen_tokenizer_dir": str(self.tok_dir),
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
            "crf": 16, "pix_fmt": "yuv420p", "facefix": True,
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

    def _preview(self, doc=None, req_overrides=None):
        req = self._req(**(req_overrides or {}))
        with patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: f"/tools with space/{name}"), \
             patch.object(studio, "probe_media_file", side_effect=self._probe):
            return studio._preview_render_plan(
                studio.PreviewCmdReq(task="video", mode="pro", params=req.model_dump()),
                self.cfg, doc or self.doc)

    def test_facefix_argv_executes_whitelist_and_effective_metadata(self):
        plan = self._plan(req_overrides={"audio_mode": "forced", "mask_feather": 8})
        self.assertTrue(plan["ok"], plan["conflicts"])
        cmd = plan["cmd"]
        self.assertEqual(cmd.count("--facefix"), 1, cmd)
        f_idx = cmd.index("--facefix")
        # Bare toggle: the next token must be another flag (or -o), never a stray value.
        self.assertTrue(f_idx + 1 < len(cmd))
        self.assertTrue(cmd[f_idx + 1].startswith("-"), cmd[f_idx:f_idx + 2])
        self.assertEqual(cmd[cmd.index("--canvas") + 1], str(self.canvas))
        self.assertEqual(cmd[cmd.index("--mask") + 1], f"{self.mask}:feather=8")
        self.assertEqual(cmd[cmd.index("--tokenizer") + 1], str(self.tok_dir))
        self.assertEqual(cmd[cmd.index("--checkpoint") + 1],
                         str(self.root / "models with space/diffusion_models/fl2va model.safetensors"))
        self.assertEqual(cmd[cmd.index("--text-encoder") + 1],
                         str(self.root / "models with space/text_encoders/qwen int8.safetensors"))
        self.assertEqual(cmd[cmd.index("--video-vae") + 1],
                         str(self.root / "models with space/vae/video vae.safetensors"))
        self.assertEqual(cmd[cmd.index("--audio-vae") + 1],
                         str(self.root / "models with space/vae/audio vae.safetensors"))
        for flag, value in [
            ("--denoise", "0.85"), ("--diff-diffusion", "off"), ("--audio", "forced"),
            ("--prompt", "@prompt.txt"), ("--size", "256x256"), ("--frames", "24"),
            ("--steps", "25"), ("--shift", "6/3"), ("--cfg", "1"), ("--seed", "12345"),
            ("--sampler", "euler"), ("--crf", "16"), ("--pix-fmt", "yuv420p"),
            ("--ffmpeg", "/tools with space/ffmpeg"), ("--ffprobe", "/tools with space/ffprobe"),
            ("-o", str(self.out)),
        ]:
            self.assertIn(flag, cmd, flag)
            self.assertEqual(cmd[cmd.index(flag) + 1], value, flag)
        # No unsupported, duplicate or megapixels flags are emitted.
        self.assertNotIn("--megapixels", cmd)
        for banned in ("--lora", "--step-cache", "--video-preset", "--knots", "--first-frame",
                       "--last-frame", "--ref", "--spark", "--cuda-graph", "--window-frames",
                       "--gpu-limit", "--remake", "--pins", "--latent-upscaler"):
            self.assertNotIn(banned, cmd)
        fl = [t for t in cmd if t.startswith("--")]
        self.assertEqual(len(fl), len(set(fl)), fl)
        eff = plan["effective"]
        self.assertTrue(eff["video_inpaint"])
        self.assertTrue(eff["rocm_video_inpaint"])
        self.assertEqual(eff["video_submode"], "inpaint")
        self.assertEqual(eff["canvas"], str(self.canvas))
        self.assertTrue(eff["facefix"])
        self.assertEqual(eff["facefix_min_mp"], 0.26)
        self.assertEqual(eff["facefix_spatial_multiple"], 32)
        self.assertFalse(eff["facefix_explicit_megapixels"])
        self.assertFalse(eff["facefix_device_validated"])
        self.assertEqual(eff["size"], "256x256")
        self.assertEqual(eff["frames"], 24)
        self.assertEqual(eff["padded_frames"], 39)
        self.assertEqual(eff["denoise"], 0.85)
        self.assertEqual(eff["audio_arg"], "forced")
        self.assertEqual(eff["audio"], "forced")
        summary = plan["vram_plan"]["summary"]
        self.assertIn("FaceFix", summary)
        self.assertIn("局部精修", summary)
        self.assertIn("0.26MP", summary)
        self.assertIn("实机验证", summary)

    def test_facefix_defaults_when_caps_omit_optional_contract_fields(self):
        caps = json.loads(json.dumps(self.doc["capabilities"]))
        for key in ("video_inpaint_facefix_min_mp", "video_inpaint_facefix_spatial_multiple",
                    "video_inpaint_facefix_explicit_megapixels", "video_inpaint_facefix_device_validated"):
            caps.pop(key, None)
        plan = self._plan(doc=dict(self.doc, capabilities=caps))
        self.assertTrue(plan["ok"], plan["conflicts"])
        self.assertEqual(plan["effective"]["facefix_min_mp"], 0.26)
        self.assertEqual(plan["effective"]["facefix_spatial_multiple"], 32)
        self.assertFalse(plan["effective"]["facefix_explicit_megapixels"])
        self.assertFalse(plan["effective"]["facefix_device_validated"])
        self.assertEqual(plan["cmd"].count("--facefix"), 1)

    def test_plain_inpaint_without_facefix_keeps_argv_and_metadata_unchanged(self):
        plan = self._plan(req_overrides={"facefix": False})
        self.assertTrue(plan["ok"], plan["conflicts"])
        self.assertNotIn("--facefix", plan["cmd"])
        self.assertNotIn("--megapixels", plan["cmd"])
        eff = plan["effective"]
        self.assertNotIn("facefix", eff)
        self.assertNotIn("video_inpaint", eff)
        self.assertNotIn("canvas", eff)
        self.assertNotIn("audio", eff)
        self.assertFalse(eff["device_validated"])
        self.assertEqual(eff["frames"], 24)
        summary = plan["vram_plan"]["summary"]
        self.assertNotIn("FaceFix", summary)
        self.assertIn("尚未实机验证", summary)

    def test_facefix_requires_explicit_mask(self):
        for mask in ("", "   ", "off", "none", " OFF ", "None"):
            with self.subTest(mask=mask):
                plan = self._plan(req_overrides={"mask_path": mask})
                self.assertFalse(plan["ok"])
                self.assertEqual(plan["cmd"], [])
                self.assertEqual(plan["cmd_display"], "")
                ids = [c["id"] for c in plan["conflicts"]]
                self.assertIn("rocm_inpaint_facefix_mask", ids)
                msg = " ".join(c["message"] for c in plan["conflicts"])
                self.assertIn("--mask", msg)
                self.assertIn("FaceFix", msg)

    def test_old_engine_without_facefix_capability_is_rejected_readably(self):
        for value in ("missing", False, None, "true"):
            caps = json.loads(json.dumps(self.doc["capabilities"]))
            if value == "missing":
                caps.pop("video_inpaint_facefix", None)
            else:
                caps["video_inpaint_facefix"] = value
            with self.subTest(value=value):
                plan = self._plan(doc=dict(self.doc, capabilities=caps))
                self.assertFalse(plan["ok"])
                self.assertEqual(plan["cmd"], [])
                self.assertEqual(plan["cmd_display"], "")
                ids = [c["id"] for c in plan["conflicts"]]
                self.assertIn("rocm_inpaint_facefix", ids)
                msg = " ".join(c["message"] for c in plan["conflicts"])
                self.assertIn("FaceFix", msg)
                self.assertIn("video_inpaint_facefix", msg)
                # Preview readiness surfaces the same readable conflict.
                preview = self._preview(doc=dict(self.doc, capabilities=caps))
                self.assertFalse(preview["readiness"]["ready"])
                self.assertTrue(any("FaceFix" in r for r in preview["readiness"]["reasons"]),
                                preview["readiness"])

    def test_non_gfx1100_and_standard_video_routes_reject_facefix(self):
        for arch in ("gfx1030", "gfx906", ""):
            with self.subTest(arch=arch):
                plan = self._plan(doc=dict(self.doc, gpu_arch=arch))
                self.assertFalse(plan["ok"])
                self.assertEqual(plan["cmd"], [])
                ids = [c["id"] for c in plan["conflicts"]]
                self.assertIn("rocm_inpaint_facefix", ids)
                msg = " ".join(c["message"] for c in plan["conflicts"])
                self.assertIn("gfx1100", msg)
        # Standard video route keeps rejecting facefix via _rocm_video_inputs.
        req = self._req(video_submode="standard", canvas_path="", mask_path="")
        with patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: f"/tools/{name}"):
            plan = studio.compile_video_plan(req, self.cfg, self.doc, out_path_str=str(self.out))
        self.assertFalse(plan["ok"])
        self.assertIn("rocm_video_input", [c["id"] for c in plan["conflicts"]])
        self.assertNotIn("--facefix", plan["cmd"])

    def test_facefix_rejects_explicit_megapixels(self):
        for overrides, needle in [
            ({"megapixels": "0.5"}, "0.26MP"),
            ({"extra_args": "--megapixels 0.5"}, "--megapixels"),
        ]:
            with self.subTest(overrides=overrides):
                plan = self._plan(req_overrides=overrides)
                self.assertFalse(plan["ok"])
                self.assertEqual(plan["cmd"], [])
                ids = [c["id"] for c in plan["conflicts"]]
                self.assertIn("rocm_inpaint_facefix_megapixels", ids)
                msg = " ".join(c["message"] for c in plan["conflicts"])
                self.assertIn("megapixels", msg)
                self.assertIn(needle, msg)

    def test_image_inpaint_facefix_stays_rejected_on_rocm(self):
        doc = dict(self.doc)
        doc["capabilities"] = {"inpaint": True, "dit_quant": ["w4a8", "int8"]}
        scan = {
            "available_dit": [
                {"filename": "h3_ref2va_int8.safetensors", "role": "ref2va", "precision": "int8"},
                {"filename": "h3_image_int8.safetensors", "role": "image", "precision": "int8"},
            ],
            "available_text_encoders": [
                {"filename": "qwen_int8.safetensors", "precision": "int8"},
            ],
            "available_image_vaes": [{"filename": "minimax_h3_image_vae_fp16.safetensors"}],
            "available_loras": [{"filename": "pika_ref2va.safetensors", "role": "ref2va"}],
            "catalog": [{"id": k, "installed": True} for k in ("video_vae_int8", "audio_vae_fp32")],
        }
        req = studio.ImageGenReq(
            prompt="绿色沙发", aspect="custom", size="512x512", lora="auto",
            canvas_path="底图.png", mask_path="蒙版.png", mask_invert=True,
            mask_grow=4, mask_feather=8, denoise=0.75, diff_diffusion="on",
            facefix=True, expert_override=True,
        )
        with patch.object(studio, "scan_models_directory", return_value=scan):
            plan = studio.compile_image_plan(
                req, {"models_dir": "models", "comfyui_fallback": False}, doc)
        self.assertFalse(plan["ok"])
        self.assertIn("rocm_no_facefix", [c["id"] for c in plan["conflicts"]])

    def test_status_and_preview_expose_facefix_capability(self):
        st = json.loads(json.dumps(self.scan))
        studio._rocm_image_status(st, self.doc["capabilities"], gpu_arch="gfx1100")
        self.assertTrue(st["rocm_video_inpaint_supported"])
        self.assertTrue(st["rocm_video_inpaint_ready"])
        self.assertTrue(st["rocm_video_inpaint_facefix_supported"])
        self.assertTrue(st["rocm_video_inpaint_facefix_ready"])
        self.assertEqual(st["rocm_video_inpaint_facefix_missing"], [])
        self.assertEqual(st["rocm_video_inpaint_facefix_min_mp"], 0.26)
        self.assertEqual(st["rocm_video_inpaint_facefix_spatial_multiple"], 32)
        self.assertFalse(st["rocm_video_inpaint_facefix_explicit_megapixels"])
        self.assertFalse(st["rocm_video_inpaint_facefix_device_validated"])
        old_caps = {k: v for k, v in self.doc["capabilities"].items() if k != "video_inpaint_facefix"}
        for caps, arch in [(old_caps, "gfx1100"), (self.doc["capabilities"], "gfx1030")]:
            st2 = json.loads(json.dumps(self.scan))
            studio._rocm_image_status(st2, caps, gpu_arch=arch)
            self.assertFalse(st2["rocm_video_inpaint_facefix_supported"])
            self.assertFalse(st2["rocm_video_inpaint_facefix_ready"])
        st3 = json.loads(json.dumps(self.scan))
        st3["available_dit"] = []
        studio._rocm_image_status(st3, self.doc["capabilities"], gpu_arch="gfx1100")
        self.assertFalse(st3["rocm_video_inpaint_facefix_ready"])
        self.assertIn("video_dit_int4", st3["rocm_video_inpaint_facefix_missing"])

        preview = self._preview()
        self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
        self.assertIn("--facefix", preview["cmd_display"])
        self.assertEqual(preview["cmd_display"].split().count("--facefix"), 1)
        eff = preview["effective"]
        self.assertTrue(eff["facefix"])
        self.assertEqual(eff["facefix_min_mp"], 0.26)
        self.assertEqual(eff["facefix_spatial_multiple"], 32)
        self.assertFalse(eff["facefix_device_validated"])

    def test_worker_executes_facefix_argv_and_records_meta(self):
        self.probe_output = {
            "probed": True, "width": 256, "height": 256, "fps": 24.0,
            "duration": 1.0, "nb_frames": 24, "has_audio": True,
        }
        req = self._req(seconds=1.0, audio_mode="forced", facefix=True)
        captured = {}

        def fake_render(cmd, *, env, capture_tela_hud, video_profile):
            captured["cmd"] = cmd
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
            self.assertEqual(captured["cmd"].count("--facefix"), 1)
            self.assertIn("--mask", captured["cmd"])
            self.assertIn("--canvas", captured["cmd"])
            self.assertIn("--tokenizer", captured["cmd"])
            meta = json.loads(out_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["video_submode"], "inpaint")
            self.assertTrue(meta["inpaint_facefix"])
            self.assertEqual(meta["inpaint_facefix_min_mp"], 0.26)
            self.assertEqual(meta["inpaint_facefix_spatial_multiple"], 32)
            self.assertFalse(meta["inpaint_facefix_device_validated"])
            self.assertEqual(meta["delivered_frames"], 24)
            self.assertEqual(meta["sampling_frames"], 39)
            self.assertEqual(list(Path(out_root).glob("*prompt.txt")), [])


if __name__ == "__main__":
    unittest.main()
