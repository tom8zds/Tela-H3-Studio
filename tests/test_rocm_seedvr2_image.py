"""ROCm SeedVR2 3B still-image upscale: capability gate, argv, worker and readiness."""
import copy
import json
import re
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import app as studio
from studio.compilers import rocm_pipelines as rp
from studio.services import generation_runner as gr
from tests.test_rocm_upscale import FORBIDDEN_FLAGS
from tests.test_rocm_seedvr2_upscale import SEEDVR2_VU


SEEDVR2_IMAGE_VU = copy.deepcopy(SEEDVR2_VU)
SEEDVR2_IMAGE_VU.update({
    "image": False,
    "seedvr2_image": True,
    "seedvr2_image_formats": ["png", "jpg", "jpeg", "webp"],
    "seedvr2_image_modes": ["x2"],
    "seedvr2_image_modifiers": ["x2", "vae", "quant", "color-fix", "tile", "tile-overlap", "noise", "seed"],
    "seedvr2_image_single_frame": True,
    "seedvr2_image_no_audio": True,
    "seedvr2_image_cli": "tela render -i face.png --upscaler seedvr2-3b -o face_2x.png",
    "seedvr2_image_device_validated": False,
})

IMAGE_ALLOWED_FLAGS = {
    "--models", "-i", "--input", "--upscaler", "-o", "--output", "--out",
    "--vae", "--device", "--seed", "--vram-budget", "--ram-budget", "--ffmpeg", "--ffprobe",
}
IMAGE_FORBIDDEN_FLAGS = FORBIDDEN_FLAGS | {"--crf", "--pix-fmt"}
IMAGE_MODIFIER_KEYS = {"vae", "quant", "color-fix", "tile", "tile-overlap", "noise", "seed"}
IMAGE_OUTPUT_EXTS = (".png", ".jpg", ".jpeg", ".webp")


def validate_native_seedvr2_image_argv(argv):
    """Mirror the native still-image parser whitelist without executing anything."""
    assert argv and argv[0]
    assert argv[1] == "render", argv[:2]
    seen = set()
    spec_mod_keys = set()
    i = 2
    while i < len(argv):
        key = argv[i]
        assert key.startswith("-"), f"unexpected positional argv token: {key!r}"
        assert key in IMAGE_ALLOWED_FLAGS, f"unsupported native option: {key}"
        assert key not in IMAGE_FORBIDDEN_FLAGS, f"forbidden image option: {key}"
        assert i + 1 < len(argv), f"missing value for {key}"
        val = argv[i + 1]
        assert not val.startswith("--"), f"missing value for {key}: {val!r}"
        assert key not in seen, f"duplicate {key}"
        seen.add(key)
        if key == "--upscaler":
            tokens = val.split(":")
            assert tokens[0], val
            assert tokens[1] == "x2", f"image upscaler must be x2 only: {val}"
            for tok in tokens[2:]:
                assert "=" in tok, f"unknown modifier {tok!r}"
                mk, mv = tok.split("=", 1)
                assert mk in IMAGE_MODIFIER_KEYS, mk
                assert mk not in spec_mod_keys, f"duplicate modifier {mk}"
                spec_mod_keys.add(mk)
                if mk == "quant":
                    assert mv in {"auto", "int8", "bf16"}
                elif mk == "color-fix":
                    assert mv in {"lab", "wavelet", "adain", "off"}
                elif mk == "tile":
                    t = int(mv)
                    assert t == 0 or (t >= 64 and t % 16 == 0)
                elif mk == "tile-overlap":
                    t = int(mv)
                    assert t >= 0 and t % 8 == 0
                elif mk == "noise":
                    assert 0.0 <= float(mv) <= 2.0
                elif mk == "seed":
                    assert int(mv) >= 0
        elif key == "--seed":
            assert int(val) >= 0 or val == "-1"
        elif key == "--device":
            assert int(val) >= 0
        i += 2
    assert {"-i", "--upscaler", "-o"} <= seen, seen
    assert "--seed" not in seen, "seed must stay in the upscaler spec for SeedVR2"
    assert not ("--vae" in seen and "vae" in spec_mod_keys), \
        "vae given twice: --vae and :vae= are mutually exclusive"
    assert not ("--crf" in seen or "--pix-fmt" in seen), argv
    inputs = [argv[idx + 1] for idx, tok in enumerate(argv) if tok in ("-i", "--input")]
    out = argv[argv.index("-o") + 1]
    assert inputs
    assert Path(inputs[0]).suffix.lower() in IMAGE_OUTPUT_EXTS, inputs[0]
    assert out.lower().endswith(IMAGE_OUTPUT_EXTS), out
    assert not (IMAGE_FORBIDDEN_FLAGS & set(argv))


class RocmSeedVr2ImageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.models_dir = self.root / "模型 目录"
        self.models_dir.mkdir(parents=True)
        self.media_dir = self.root / "素材 目录"
        self.media_dir.mkdir(parents=True)
        self.video = self.media_dir / "clip with space.mp4"
        self.video.write_bytes(b"fake video container")
        self.images = {}
        for ext in ("png", "jpg", "jpeg", "webp"):
            path = self.media_dir / f"still image.{ext}"
            path.write_bytes(b"fake image")
            self.images[ext] = path
        self.image = self.images["png"]
        self.out_dir = self.root / "输出 目录"
        self.out_dir.mkdir(parents=True)
        self.tela = self.root / "bin 目录" / "tela"
        self.tela.parent.mkdir(parents=True)
        self.tela.write_bytes(b"fake tela")
        self.ffmpeg = str(self.root / "工具 目录" / "ffmpeg")
        self.ffprobe = str(self.root / "工具 目录" / "ffprobe")
        self.ckpt_3b = self.models_dir / "diffusion_models" / "seedvr2_3b_int8_convrot.safetensors"
        self.ckpt_3b_bf16 = self.root / "路径 含空格" / "seedvr2_3b_bf16.safetensors"
        self.ckpt_7b = self.models_dir / "diffusion_models" / "seedvr2_7b_sharp_fp16.safetensors"
        self.vae = self.models_dir / "vae" / "seedvr2_ema_vae_fp16.safetensors"
        self.vae_spaces = self.root / "VAE 目录" / "seedvr2_ema_vae_fp16.safetensors"
        self.relay_ckpt = self.models_dir / "diffusion_models" / "relayvsr_x2_lightx2v_int8_convrot.safetensors"
        self.relay_vae = self.models_dir / "vae" / "relayvsr_flash_vae_x2_fp32.safetensors"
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
            "capabilities": {
                "inpaint": True, "dit_quant": ["w4a8", "int8"], "upscale": False,
                "video_upscale": copy.deepcopy(SEEDVR2_IMAGE_VU),
            },
        }

    def tearDown(self):
        self._tmp.cleanup()

    def _scan(self, *, seed3=True, seed3_bf16=False, seed7=False, seed_vae=True,
              vae_in_spaces=False, relay=True, relay_vae=True):
        upscalers = []
        if relay:
            upscalers.append({
                "filename": "relayvsr_x2_lightx2v_int8_convrot.safetensors",
                "abs_path": str(self.relay_ckpt), "family": "relayvsr", "variant": "x2",
                "scale_factor": 2, "precision": "int8", "supports_bf16_optout": False,
                "compatible": True, "from_fallback": False, "folder": "diffusion_models",
            })
        if seed3_bf16:
            upscalers.append({
                "filename": "seedvr2_3b_bf16.safetensors",
                "abs_path": str(self.ckpt_3b_bf16), "family": "seedvr2", "variant": "3b",
                "scale_factor": 2, "precision": "bf16", "supports_bf16_optout": True,
                "compatible": True, "from_fallback": False, "folder": "diffusion_models",
            })
        if seed3:
            upscalers.append({
                "filename": "seedvr2_3b_int8_convrot.safetensors",
                "abs_path": str(self.ckpt_3b), "family": "seedvr2", "variant": "3b",
                "scale_factor": 2, "precision": "int8", "supports_bf16_optout": False,
                "compatible": True, "from_fallback": False, "folder": "diffusion_models",
            })
        if seed7:
            upscalers.append({
                "filename": "seedvr2_7b_sharp_fp16.safetensors",
                "abs_path": str(self.ckpt_7b), "family": "seedvr2", "variant": "7b",
                "scale_factor": 2, "precision": "fp16", "supports_bf16_optout": True,
                "compatible": True, "from_fallback": False, "folder": "diffusion_models",
            })
        vaes = []
        if relay_vae:
            vaes.append({
                "filename": "relayvsr_flash_vae_x2_fp32.safetensors", "abs_path": str(self.relay_vae),
                "family": "relayvsr", "upscale_factor": 2, "from_fallback": False,
            })
        if seed_vae:
            vaes.append({
                "filename": "seedvr2_ema_vae_fp16.safetensors",
                "abs_path": str(self.vae_spaces if vae_in_spaces else self.vae),
                "family": "seedvr2", "upscale_factor": 2,
                "from_fallback": bool(vae_in_spaces),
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

    def _plan(self, scan=None, doc=None, cfg=None, out_path=None, preview=False,
              find_tool=None, **kwargs):
        scan = scan if scan is not None else self._scan()
        cfg = cfg if cfg is not None else self.cfg
        req_data = {
            "input_path": str(self.image), "upscaler": "seedvr2-3b", "scale": 2.0,
            "quant": "int8", "detail": 1.0, "interval": 15, "seed": -1,
        }
        req_data.update(kwargs)
        req = studio.UpscaleReq(**req_data)
        if find_tool is None:
            find_tool = lambda name: self.ffmpeg if name == "ffmpeg" else self.ffprobe
        with patch.object(studio, "scan_models_directory", return_value=scan), \
             patch.object(studio, "find_tool", side_effect=find_tool), \
             patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True):
            return studio.compile_upscale_plan(
                req, cfg, doc if doc is not None else self.doc,
                out_path_str=str(out_path if out_path is not None else self.out_dir / "out image.png"),
                is_preview=preview,
            )

    def _conflict_ids(self, plan):
        return {c["id"] for c in plan["conflicts"]}

    def _assert_blocked(self, plan, cid):
        self.assertIn(cid, self._conflict_ids(plan), plan["conflicts"])
        self.assertFalse(plan["ok"])
        self.assertEqual(plan["cmd"], [])
        self.assertFalse(studio._plan_readiness(plan, "upscale")["ready"], plan["conflicts"])
        with self.assertRaises(RuntimeError):
            studio._raise_if_plan_blocked(plan)
        hit = next(c for c in plan["conflicts"] if c["id"] == cid)
        self.assertTrue(hit["message"].strip())
        return hit

    def test_seedvr2_image_png_jpeg_webp_argv_and_effective(self):
        scan = self._scan()
        for ext in ("png", "jpg", "jpeg", "webp"):
            with self.subTest(ext=ext):
                out_path = self.out_dir / f"still image_2x.{ext}"
                plan = self._plan(scan=scan, input_path=str(self.images[ext]), out_path=out_path)
                self.assertTrue(plan["ok"], plan["conflicts"])
                self.assertEqual(plan["conflicts"], [])
                argv = plan["cmd"]
                validate_native_seedvr2_image_argv(argv)
                self.assertEqual(argv.count("--upscaler"), 1)
                self.assertEqual(argv.count("--vae"), 1)
                self.assertEqual(argv.count("--models"), 1)
                self.assertEqual(argv.count("-i"), 1)
                self.assertEqual(argv.count("-o"), 1)
                spec = argv[argv.index("--upscaler") + 1]
                self.assertEqual(spec, "seedvr2_3b_int8_convrot.safetensors:x2")
                self.assertEqual(argv[argv.index("--vae") + 1], "seedvr2_ema_vae_fp16.safetensors")
                self.assertEqual(argv[argv.index("--models") + 1],
                                 str(self.models_dir).replace("\\", "/"))
                self.assertEqual(argv[argv.index("-i") + 1], str(self.images[ext]))
                self.assertEqual(argv[argv.index("-o") + 1], str(out_path))
                self.assertEqual(Path(argv[argv.index("-o") + 1]).suffix.lower(), f".{ext}")
                for forbidden in ("--crf", "--pix-fmt", "--prompt", "--checkpoint",
                                  "--preview", "--frames", "--ffmpeg", "--ffprobe", "--seed"):
                    self.assertNotIn(forbidden, argv)
                eff = plan["effective"]
                self.assertEqual(eff["upscaler_family"], "seedvr2")
                self.assertEqual(eff["target"], "image")
                self.assertIs(eff["image"], True)
                self.assertEqual(eff["formats"], ["png", "jpg", "jpeg", "webp"])
                self.assertEqual(eff["image_formats"], ["png", "jpg", "jpeg", "webp"])
                self.assertEqual(eff["image_modes"], ["x2"])
                self.assertEqual(eff["scale"], 2.0)
                self.assertEqual(eff["quant"], "int8")
                self.assertEqual(eff["color_fix"], "lab")
                self.assertEqual(eff["tile"], 0)
                self.assertEqual(eff["tile_overlap"], 64)
                self.assertEqual(eff["noise"], 1.0)
                self.assertEqual(eff["vae"], "seedvr2_ema_vae_fp16.safetensors")
                self.assertEqual(eff["seed"], -1)
                self.assertIs(eff["device_validated"], False)
                self.assertIs(eff["seedvr2_image_device_validated"], False)
                self.assertIs(eff["single_frame"], True)
                self.assertIsNone(eff["crf"])
                self.assertIsNone(eff["pix_fmt"])
                summary = plan["vram_plan"]["summary"]
                self.assertIn("SeedVR2 3B 图像 ×2", summary)
                self.assertIn("未实机验证", summary)

        # Missing ffmpeg/ffprobe must not block the still-image path.
        plan_no_ff = self._plan(scan=scan, find_tool=lambda _name: "")
        self.assertTrue(plan_no_ff["ok"], plan_no_ff["conflicts"])
        validate_native_seedvr2_image_argv(plan_no_ff["cmd"])
        with patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "find_tool", return_value=""), \
             patch.object(studio, "scan_models_directory", return_value=scan):
            self.assertTrue(studio._plan_readiness(plan_no_ff, "upscale")["ready"])

        # Auto preview output preserves the image extension.
        with patch.object(studio, "scan_models_directory", return_value=scan), \
             patch.object(studio, "find_tool", return_value=""), \
             patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True):
            auto_jpg = studio.compile_upscale_plan(
                studio.UpscaleReq(input_path=str(self.images["jpg"]), upscaler="seedvr2-3b"),
                self.cfg, self.doc, is_preview=True,
            )
            auto_webp = studio.compile_upscale_plan(
                studio.UpscaleReq(input_path=str(self.images["webp"]), upscaler="seedvr2-3b"),
                self.cfg, self.doc, out_path_str="<auto>",
            )
        self.assertTrue(auto_jpg["ok"], auto_jpg["conflicts"])
        self.assertEqual(auto_jpg["cmd"][auto_jpg["cmd"].index("-o") + 1],
                         "outputs/upscales/preview.jpg")
        self.assertTrue(auto_webp["ok"], auto_webp["conflicts"])
        self.assertEqual(auto_webp["cmd"][auto_webp["cmd"].index("-o") + 1],
                         "outputs/upscales/output.webp")

    def test_seedvr2_image_modifiers_seed_carrier_and_vae_override(self):
        scan = self._scan(seed3=False, seed3_bf16=True)
        plan = self._plan(
            scan=scan, upscaler="seedvr2-3b", quant="bf16", color_fix="wavelet",
            tile=512, tile_overlap=32, noise=0.5, seed=42, batch_size=0, overlap=2,
        )
        self.assertTrue(plan["ok"], plan["conflicts"])
        argv = plan["cmd"]
        validate_native_seedvr2_image_argv(argv)
        spec = argv[argv.index("--upscaler") + 1]
        self.assertEqual(
            spec,
            "seedvr2_3b_bf16.safetensors:x2:quant=bf16:color-fix=wavelet:"
            "tile=512:tile-overlap=32:noise=0.5:seed=42",
        )
        self.assertNotIn("--seed", argv)
        self.assertEqual([t for t in spec.split(":") if t.startswith("seed=")], ["seed=42"])
        self.assertEqual(spec.count("seed=42"), 1)
        eff = plan["effective"]
        self.assertEqual(eff["quant"], "bf16")
        self.assertEqual(eff["color_fix"], "wavelet")
        self.assertEqual(eff["tile"], 512)
        self.assertEqual(eff["tile_overlap"], 32)
        self.assertEqual(eff["noise"], 0.5)
        self.assertEqual(eff["seed"], 42)
        self.assertEqual(eff["upscaler"], spec)

        # `:seed=` modifier overrides req.seed while staying a single carrier.
        mod_plan = self._plan(scan=scan, upscaler="seedvr2-3b:seed=7", seed=12345)
        self.assertTrue(mod_plan["ok"], mod_plan["conflicts"])
        argv = mod_plan["cmd"]
        validate_native_seedvr2_image_argv(argv)
        self.assertEqual(argv[argv.index("--upscaler") + 1],
                         "seedvr2_3b_bf16.safetensors:x2:seed=7")
        self.assertNotIn("--seed", argv)
        self.assertEqual(mod_plan["effective"]["seed"], 7)

        # Explicit VAE override with spaces stays one token and is not duplicated.
        scan_vae = self._scan(vae_in_spaces=True)
        plan_vae = self._plan(
            scan=scan_vae, upscaler=f"seedvr2-3b:x2:vae={str(self.vae_spaces)}",
        )
        self.assertTrue(plan_vae["ok"], plan_vae["conflicts"])
        validate_native_seedvr2_image_argv(plan_vae["cmd"])
        self.assertEqual(plan_vae["cmd"].count("--vae"), 1)
        spec_vae = plan_vae["cmd"][plan_vae["cmd"].index("--upscaler") + 1]
        self.assertNotIn("vae=", spec_vae)
        self.assertEqual(plan_vae["cmd"][plan_vae["cmd"].index("--vae") + 1],
                         str(self.vae_spaces).replace("\\", "/"))

    def test_seedvr2_image_rejections_and_mixed_directions(self):
        old_doc = copy.deepcopy(self.doc)
        old_doc["capabilities"]["video_upscale"] = copy.deepcopy(SEEDVR2_VU)
        img_false_doc = copy.deepcopy(self.doc)
        img_false_doc["capabilities"]["video_upscale"]["seedvr2_image"] = False
        png_only_doc = copy.deepcopy(self.doc)
        png_only_doc["capabilities"]["video_upscale"]["seedvr2_image_formats"] = ["png"]
        bad_modes_doc = copy.deepcopy(self.doc)
        bad_modes_doc["capabilities"]["video_upscale"]["seedvr2_image_modes"] = ["x4"]
        limited_mod_doc = copy.deepcopy(self.doc)
        limited_mod_doc["capabilities"]["video_upscale"]["seedvr2_image_modifiers"] = [
            "x2", "vae", "quant", "color-fix",
        ]
        cases = [
            ("old_engine_no_image", dict(doc=old_doc), "rocm_video_upscale_input"),
            ("image_flag_false", dict(doc=img_false_doc), "rocm_video_upscale_input"),
            ("format_not_declared_jpg", dict(doc=png_only_doc, input_path=str(self.images["jpg"])),
             "rocm_video_upscale_input"),
            ("modes_without_x2", dict(doc=bad_modes_doc), "rocm_video_upscale_input"),
            ("bmp_unsupported", dict(input_path=str(self.media_dir / "face.bmp")),
             "rocm_video_upscale_input"),
            ("missing_ckpt", dict(scan=self._scan(seed3=False)), "upscaler_ckpt_missing"),
            ("missing_vae", dict(scan=self._scan(seed_vae=False)), "upscaler_vae_missing"),
            ("7b_alias", dict(scan=self._scan(seed3=True, seed7=True), upscaler="seedvr2-7b"),
             "rocm_video_upscale_engine"),
            ("7b_filename", dict(scan=self._scan(seed3=True, seed7=True),
                                 upscaler="seedvr2_7b_sharp_fp16.safetensors"),
             "rocm_video_upscale_engine"),
            ("relay_image", dict(upscaler="relayvsr"), "rocm_video_upscale_input"),
            ("scale_1", dict(scale=1), "rocm_video_upscale_scale"),
            ("scale_4", dict(scale=4), "rocm_video_upscale_scale"),
            ("scale_mod_x4", dict(upscaler="seedvr2-3b:x4"), "rocm_video_upscale_scale"),
            ("image_to_video_out", dict(out_path=self.out_dir / "out.mp4"),
             "rocm_video_upscale_output"),
            ("image_to_gif_out", dict(out_path=self.out_dir / "out.gif"),
             "rocm_video_upscale_output"),
            ("same_output", dict(out_path=self.image), "rocm_video_upscale_output"),
            ("video_to_image_out", dict(input_path=str(self.video),
                                        out_path=self.out_dir / "video_out.png"),
             "rocm_video_upscale_output"),
            ("image_crf", dict(crf=18), "rocm_video_upscale_format"),
            ("image_pix_fmt", dict(pix_fmt="yuv444p"), "rocm_video_upscale_format"),
            ("image_batch", dict(batch_size=5), "rocm_video_upscale_batch"),
            ("image_batch_mod", dict(upscaler="seedvr2-3b:batch=5"),
             "rocm_video_upscale_unsupported_field"),
            ("image_overlap", dict(overlap=0), "rocm_video_upscale_overlap"),
            ("image_overlap_mod", dict(upscaler="seedvr2-3b:overlap=2"),
             "rocm_video_upscale_unsupported_field"),
            ("unknown_modifier", dict(upscaler="seedvr2-3b:foo=bar"),
             "rocm_video_upscale_modifier"),
            ("limited_cap_modifier", dict(doc=limited_mod_doc, tile=512),
             "rocm_video_upscale_modifier"),
            ("relay_detail", dict(detail=0.5), "rocm_video_upscale_unsupported_field"),
            ("relay_interval", dict(interval=12), "rocm_video_upscale_unsupported_field"),
            ("extra_args", dict(extra_args="--preview on"), "rocm_video_upscale_extra"),
            ("missing_input_file", dict(input_path=str(self.media_dir / "missing.png")),
             "upscale_input_not_found"),
        ]
        for name, kwargs, cid in cases:
            with self.subTest(name=name, cid=cid):
                plan = self._plan(**kwargs)
                self._assert_blocked(plan, cid)
        hit7 = self._assert_blocked(
            self._plan(scan=self._scan(seed3=True, seed7=True), upscaler="seedvr2-7b"),
            "rocm_video_upscale_engine",
        )
        self.assertIn("7B", hit7["message"])
        self.assertIn("图像", hit7["message"])
        hit_relay = self._assert_blocked(self._plan(upscaler="relayvsr"),
                                         "rocm_video_upscale_input")
        self.assertIn("RelayVSR", hit_relay["message"])
        self.assertIn("图片", hit_relay["message"])
        hit_old = self._assert_blocked(self._plan(doc=old_doc), "rocm_video_upscale_input")
        self.assertIn("seedvr2_image", hit_old["message"])
        hit_mix = self._assert_blocked(
            self._plan(out_path=self.out_dir / "out.mp4"), "rocm_video_upscale_output")
        self.assertIn("不能输出视频文件", hit_mix["message"])

    def test_seedvr2_image_worker_naming_argv_and_meta(self):
        scan = self._scan()
        captured = []

        def fake_run(cmd, **kwargs):
            captured.append({"cmd": list(cmd), "kwargs": kwargs})
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"upscaled png")
            return 0

        with tempfile.TemporaryDirectory() as root:
            out_root = Path(root)
            (out_root / "upscales").mkdir()
            req = studio.UpscaleReq(
                input_path=str(self.images["jpg"]), upscaler="seedvr2-3b", scale=2.0,
                quant="int8", color_fix="adain", tile=256, noise=0.75, seed=-1,
            )
            with patch.object(studio, "OUTPUT_DIR", out_root), \
                 patch.object(studio, "_safe_tela_io_dir", return_value=out_root), \
                 patch.object(studio, "_refresh_doc_if_queued_stale", return_value=self.doc), \
                 patch.object(studio, "TELA_EXE", self.tela), \
                 patch.object(studio, "scan_models_directory", return_value=scan), \
                 patch.object(studio, "find_tool", return_value=""), \
                 patch.object(studio, "_probe_image_dimensions", return_value=(640, 360, 0)), \
                 patch.object(studio, "_resolve_runtime_seed", return_value=12345), \
                 patch.object(studio.TASKS, "run_cmd", side_effect=fake_run), \
                 patch.object(studio.TASKS, "log"), \
                 patch.object(studio, "_record_last_run"):
                result = studio._worker_gen_upscale(req, self.cfg, self.doc)

            self.assertRegex(result["name"], r"^up_seedvr2_\d{4}_\d{6}_2x\.png$")
            self.assertEqual(result["kind"], "upscale")
            self.assertEqual(result["size"], "640x360")
            self.assertEqual(result["seed"], 12345)
            out_path = Path(result["path"])
            self.assertTrue(out_path.is_file())
            self.assertEqual(out_path.parent, out_root / "upscales")
            self.assertEqual(result["rel"], out_path.name)
            self.assertEqual(result["url"], f"/outputs/upscales/{out_path.name}")
            meta = json.loads(out_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["kind"], "upscale")
            self.assertEqual(meta["upscaler_family"], "seedvr2")
            self.assertEqual(meta["size"], "640x360")
            self.assertEqual(meta["seed"], 12345)
            self.assertEqual(meta["requested_seed"], -1)
            self.assertEqual(meta["params"]["color_fix"], "adain")
            self.assertEqual(meta["params"]["tile"], 256)
            self.assertEqual(meta["params"]["noise"], 0.75)
            self.assertEqual(meta["params"]["seed"], -1)

        self.assertEqual(len(captured), 1)
        argv = captured[0]["cmd"]
        validate_native_seedvr2_image_argv(argv)
        self.assertEqual(argv[argv.index("--upscaler") + 1],
                         "seedvr2_3b_int8_convrot.safetensors:x2:color-fix=adain:"
                         "tile=256:tile-overlap=64:noise=0.75:seed=12345")
        self.assertEqual(argv[argv.index("-i") + 1], str(self.images["jpg"]))
        self.assertEqual(argv[argv.index("-o") + 1], str(out_path))
        self.assertNotIn("--seed", argv)

    def test_seedvr2_image_preview_plan_and_compile_plan(self):
        scan = self._scan()
        with patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "find_tool", return_value=""), \
             patch.object(studio, "scan_models_directory", return_value=scan):
            plan = studio._preview_render_plan(
                studio.PreviewCmdReq(task="upscale", params={
                    "input_path": str(self.image), "upscaler": "seedvr2-3b", "scale": 2,
                    "quant": "int8", "color_fix": "wavelet", "tile": 256,
                    "tile_overlap": 32, "noise": 0.5, "seed": 42,
                }), self.cfg, self.doc,
            )
        self.assertTrue(plan["readiness"]["ready"], plan["readiness"])
        self.assertFalse(plan["has_errors"], plan["conflicts"])
        self.assertNotIn("cmd", plan)
        display_argv = shlex.split(plan["cmd_display"])
        validate_native_seedvr2_image_argv(display_argv)
        self.assertEqual(plan["effective"]["upscaler_family"], "seedvr2")
        self.assertEqual(plan["effective"]["target"], "image")
        self.assertEqual(plan["effective"]["device_validated"], False)
        self.assertEqual(plan["effective"]["seedvr2_image_device_validated"], False)
        self.assertIn("--upscaler", plan["cmd_display"])
        self.assertIn("--vae", plan["cmd_display"])
        self.assertIn("--models", plan["cmd_display"])
        self.assertIn("SeedVR2 3B 图像 ×2", plan["vram_plan"]["summary"])
        for forbidden in ("--crf", "--pix-fmt", "--preview", "--prompt", "--checkpoint",
                          "--frames", "--spill-dir", "--gpu-limit"):
            self.assertNotIn(forbidden, plan["cmd_display"])

        # Standard compile entrypoint emits the same clean image argv for custom modifiers.
        compile_plan = self._plan(scan=scan, color_fix="adain", tile=512, noise=0.5)
        self.assertTrue(compile_plan["ok"], compile_plan["conflicts"])
        validate_native_seedvr2_image_argv(compile_plan["cmd"])

    def test_seedvr2_image_status_readiness_and_video_regression(self):
        scan = self._scan(relay=True, relay_vae=True)
        rp._rocm_image_status(scan, self.doc["capabilities"])
        self.assertTrue(scan["rocm_seedvr2_supported"])
        self.assertTrue(scan["rocm_seedvr2_ready"])
        self.assertTrue(scan["ready_for_seedvr2_3b"])
        self.assertTrue(scan["rocm_seedvr2_image_supported"])
        self.assertTrue(scan["rocm_seedvr2_image_ready"])
        self.assertTrue(scan["ready_for_seedvr2_3b_image"])
        self.assertEqual(scan["rocm_seedvr2_image_formats"], ["png", "jpg", "jpeg", "webp"])
        self.assertEqual(scan["rocm_seedvr2_image_modes"], ["x2"])
        self.assertEqual(
            scan["rocm_seedvr2_image_modifiers"],
            ["x2", "vae", "quant", "color-fix", "tile", "tile-overlap", "noise", "seed"],
        )
        self.assertIs(scan["rocm_seedvr2_image_device_validated"], False)
        self.assertEqual(scan["rocm_seedvr2_image_missing"], [])

        no_img_caps = copy.deepcopy(self.doc["capabilities"])
        no_img_caps["video_upscale"] = copy.deepcopy(SEEDVR2_VU)
        no_img_scan = self._scan()
        rp._rocm_image_status(no_img_scan, no_img_caps)
        self.assertTrue(no_img_scan["rocm_seedvr2_ready"])
        self.assertFalse(no_img_scan["rocm_seedvr2_image_supported"])
        self.assertFalse(no_img_scan["rocm_seedvr2_image_ready"])
        self.assertFalse(no_img_scan["ready_for_seedvr2_3b_image"])
        self.assertIn("capabilities.seedvr2_image", no_img_scan["rocm_seedvr2_image_missing"])

        bad_modes_caps = copy.deepcopy(self.doc["capabilities"])
        bad_modes_caps["video_upscale"]["seedvr2_image_modes"] = ["x4"]
        bad_modes_scan = self._scan()
        rp._rocm_image_status(bad_modes_scan, bad_modes_caps)
        self.assertFalse(bad_modes_scan["rocm_seedvr2_image_supported"])
        self.assertFalse(bad_modes_scan["ready_for_seedvr2_3b_image"])

        no_ckpt = self._scan(seed3=False)
        rp._rocm_image_status(no_ckpt, self.doc["capabilities"])
        self.assertFalse(no_ckpt["rocm_seedvr2_image_ready"])
        self.assertIn("checkpoint:seedvr2-3b", no_ckpt["rocm_seedvr2_image_missing"])

        no_vae = self._scan(seed_vae=False)
        rp._rocm_image_status(no_vae, self.doc["capabilities"])
        self.assertFalse(no_vae["rocm_seedvr2_image_ready"])
        self.assertIn("vae:seedvr2_ema_vae", no_vae["rocm_seedvr2_image_missing"])

        seven_only = self._scan(seed3=False, seed7=True)
        rp._rocm_image_status(seven_only, self.doc["capabilities"])
        self.assertFalse(seven_only["rocm_seedvr2_image_ready"])

        # Video SeedVR2 and RelayVSR paths keep their existing behavior with image capability present.
        video_plan = self._plan(input_path=str(self.video), out_path=self.out_dir / "video out.mp4",
                                color_fix="adain", seed=42)
        self.assertTrue(video_plan["ok"], video_plan["conflicts"])
        self.assertEqual(video_plan["effective"]["upscaler_family"], "seedvr2")
        self.assertNotIn("target", video_plan["effective"])
        self.assertEqual(video_plan["cmd"][video_plan["cmd"].index("-o") + 1],
                         str(self.out_dir / "video out.mp4"))
        self.assertIn("--ffmpeg", video_plan["cmd"])
        self.assertIn("--ffprobe", video_plan["cmd"])
        self.assertIn("ROCm 独立视频超分", video_plan["vram_plan"]["summary"])

        relay_plan = self._plan(input_path=str(self.video), out_path=self.out_dir / "relay out.mp4",
                                upscaler="relayvsr", detail=0.75, interval=10, seed=42)
        self.assertTrue(relay_plan["ok"], relay_plan["conflicts"])
        self.assertEqual(relay_plan["effective"]["upscaler_family"], "relayvsr")

        video_no_ff = self._plan(input_path=str(self.video), out_path=self.out_dir / "video out.mp4",
                                 find_tool=lambda _name: "")
        self.assertTrue({"rocm_video_upscale_ffmpeg", "rocm_video_upscale_ffprobe"}
                        <= self._conflict_ids(video_no_ff))
        self.assertEqual(video_no_ff["cmd"], [])


if __name__ == "__main__":
    unittest.main()
