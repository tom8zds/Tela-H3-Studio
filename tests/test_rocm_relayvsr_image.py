"""ROCm RelayVSR still-image upscale: capability gate, argv, worker and readiness."""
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
from tests.test_rocm_seedvr2_image import SEEDVR2_IMAGE_VU
from tests.test_rocm_upscale import FORBIDDEN_FLAGS, VU


RELAY_IMAGE_VU = copy.deepcopy(VU)
RELAY_IMAGE_VU.update({
    "models": ["relayvsr", "seedvr2-3b"],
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
    # New engine retains the SeedVR2 3B video + still-image contract.
    "seedvr2": True,
    "seedvr2_models": ["seedvr2-3b"],
    "seedvr2_scales": [2],
    "seedvr2_weights": ["int8_convrot", "bf16"],
    "seedvr2_quant": ["auto", "int8", "bf16"],
    "seedvr2_color_fix": ["lab", "wavelet", "adain", "off"],
    "seedvr2_device_validated": False,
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
    "--vae", "--device", "--vram-budget", "--ram-budget",
}
IMAGE_FORBIDDEN_FLAGS = FORBIDDEN_FLAGS | {
    "--crf", "--pix-fmt", "--ffmpeg", "--ffprobe", "--seed",
}
IMAGE_MODIFIER_KEYS = {"quant", "detail", "interval", "vae", "seed"}
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


def validate_native_relayvsr_image_argv(argv):
    """Mirror the native still-image RelayVSR parser whitelist without executing anything."""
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
            assert tokens[1] in {"x2", "x4"}, f"image upscaler must be x2/x4: {val}"
            for tok in tokens[2:]:
                assert "=" in tok, f"unknown modifier {tok!r}"
                mk, mv = tok.split("=", 1)
                assert mk in IMAGE_MODIFIER_KEYS, mk
                assert mk not in spec_mod_keys, f"duplicate modifier {mk}"
                spec_mod_keys.add(mk)
                if mk == "quant":
                    assert mv in {"auto", "int8", "bf16"}
                elif mk == "detail":
                    assert 0.0 <= float(mv) <= 1.0
                elif mk == "interval":
                    assert int(mv) >= 1
                elif mk == "seed":
                    assert int(mv) >= 0
                elif mk == "vae":
                    raise AssertionError("vae must use the single --vae carrier")
        elif key == "--device":
            assert int(val) >= 0
        i += 2
    assert {"-i", "--upscaler", "-o", "--vae"} <= seen, seen
    assert "--seed" not in seen, "seed must stay in the upscaler spec for RelayVSR images"
    assert "vae" not in spec_mod_keys, "vae given twice: --vae and :vae= are incompatible"
    inputs = [argv[idx + 1] for idx, tok in enumerate(argv) if tok in ("-i", "--input")]
    out = argv[argv.index("-o") + 1]
    assert inputs
    assert Path(inputs[0]).suffix.lower() in IMAGE_EXTS, inputs[0]
    assert out.lower().endswith(IMAGE_EXTS), out
    assert not (IMAGE_FORBIDDEN_FLAGS & set(argv))


class RocmRelayVsrImageTests(unittest.TestCase):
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
        self.bmp = self.media_dir / "face.bmp"
        self.bmp.write_bytes(b"fake bmp")
        self.out_dir = self.root / "输出 目录"
        self.out_dir.mkdir(parents=True)
        self.tela = self.root / "bin 目录" / "tela"
        self.tela.parent.mkdir(parents=True)
        self.tela.write_bytes(b"fake tela")
        self.ffmpeg = str(self.root / "工具 目录" / "ffmpeg")
        self.ffprobe = str(self.root / "工具 目录" / "ffprobe")
        self.ckpt_x2 = self.models_dir / "diffusion_models" / "relayvsr_x2_lightx2v_int8_convrot.safetensors"
        self.ckpt_x2_bf16 = self.root / "路径 含空格" / "relayvsr_x2_lightx2v_bf16.safetensors"
        self.ckpt_x4 = self.models_dir / "嵌套 权重" / "relayvsr_x4_lightx2v_bf16.safetensors"
        self.vae_x2 = self.root / "辅助 模型" / "relayvsr_flash_vae_x2_fp32.safetensors"
        self.vae_x4 = self.models_dir / "vae" / "relayvsr_flash_vae_x4_fp32.safetensors"
        self.seed_ckpt = self.models_dir / "diffusion_models" / "seedvr2_3b_int8_convrot.safetensors"
        self.seed_vae = self.models_dir / "vae" / "seedvr2_ema_vae_fp16.safetensors"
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
                "video_upscale": copy.deepcopy(RELAY_IMAGE_VU),
            },
        }

    def tearDown(self):
        self._tmp.cleanup()

    def _scan(self, *, x2=True, x2_bf16=False, x2_vae=True, x4=False, x4_vae=True,
              seed3=True, seed7=False, seed_vae=True, relay=True):
        upscalers = []
        if relay and x2:
            upscalers.append({
                "filename": "relayvsr_x2_lightx2v_int8_convrot.safetensors",
                "abs_path": str(self.ckpt_x2), "family": "relayvsr", "variant": "x2",
                "scale_factor": 2, "precision": "int8", "supports_bf16_optout": False,
                "compatible": True, "from_fallback": False, "folder": "diffusion_models",
            })
        if relay and x2_bf16:
            upscalers.append({
                "filename": "relayvsr_x2_lightx2v_bf16.safetensors",
                "abs_path": str(self.ckpt_x2_bf16), "family": "relayvsr", "variant": "x2",
                "scale_factor": 2, "precision": "bf16", "supports_bf16_optout": True,
                "compatible": True, "from_fallback": False, "folder": "diffusion_models",
            })
        if relay and x4:
            upscalers.append({
                "filename": "relayvsr_x4_lightx2v_bf16.safetensors",
                "abs_path": str(self.ckpt_x4), "family": "relayvsr", "variant": "x4",
                "scale_factor": 4, "precision": "bf16", "supports_bf16_optout": True,
                "compatible": True, "from_fallback": False, "folder": "diffusion_models",
            })
        if seed3:
            upscalers.append({
                "filename": "seedvr2_3b_int8_convrot.safetensors",
                "abs_path": str(self.seed_ckpt), "family": "seedvr2", "variant": "3b",
                "scale_factor": 2, "precision": "int8", "supports_bf16_optout": False,
                "compatible": True, "from_fallback": False, "folder": "diffusion_models",
            })
        if seed7:
            upscalers.append({
                "filename": "seedvr2_7b_sharp_fp16.safetensors",
                "abs_path": str(self.models_dir / "diffusion_models" / "seedvr2_7b_sharp_fp16.safetensors"),
                "family": "seedvr2", "variant": "7b", "scale_factor": 2, "precision": "fp16",
                "supports_bf16_optout": True, "compatible": True, "from_fallback": False,
                "folder": "diffusion_models",
            })
        vaes = []
        if relay and x2_vae:
            vaes.append({
                "filename": "relayvsr_flash_vae_x2_fp32.safetensors",
                "abs_path": str(self.vae_x2), "family": "relayvsr", "upscale_factor": 2,
                "from_fallback": False,
            })
        if relay and x4_vae:
            vaes.append({
                "filename": "relayvsr_flash_vae_x4_fp32.safetensors",
                "abs_path": str(self.vae_x4), "family": "relayvsr", "upscale_factor": 4,
                "from_fallback": False,
            })
        if seed_vae:
            vaes.append({
                "filename": "seedvr2_ema_vae_fp16.safetensors",
                "abs_path": str(self.seed_vae), "family": "seedvr2", "upscale_factor": 2,
                "from_fallback": False,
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
        scan = scan if scan is not None else self._scan(x4=True)
        cfg = cfg if cfg is not None else self.cfg
        req_data = {
            "input_path": str(self.image), "upscaler": "relayvsr", "scale": 2.0,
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

    def test_relayvsr_image_x2_x4_all_formats_argv_and_effective(self):
        scan = self._scan(x4=True)
        for alias, scale in (("relayvsr", 2), ("relayvsr-x2", 2), ("relayvsr_x2", 2),
                             ("relayvsr-x4", 4), ("relayvsr_x4", 4)):
            for ext in ("png", "jpg", "jpeg", "webp"):
                with self.subTest(alias=alias, scale=scale, ext=ext):
                    out_path = self.out_dir / f"still image_{scale}x.{ext}"
                    plan = self._plan(
                        scan=scan, upscaler=alias, scale=float(scale),
                        input_path=str(self.images[ext]), out_path=out_path,
                    )
                    self.assertTrue(plan["ok"], plan["conflicts"])
                    self.assertEqual(plan["conflicts"], [])
                    argv = plan["cmd"]
                    validate_native_relayvsr_image_argv(argv)
                    self.assertEqual(argv.count("--upscaler"), 1)
                    self.assertEqual(argv.count("--vae"), 1)
                    self.assertEqual(argv.count("--models"), 1)
                    self.assertEqual(argv.count("-i"), 1)
                    self.assertEqual(argv.count("-o"), 1)
                    spec = argv[argv.index("--upscaler") + 1]
                    ckpt_name = ("relayvsr_x4_lightx2v_bf16.safetensors" if scale == 4
                                 else "relayvsr_x2_lightx2v_int8_convrot.safetensors")
                    self.assertEqual(spec, f"{ckpt_name}:x{scale}")
                    vae_name = f"relayvsr_flash_vae_x{scale}_fp32.safetensors"
                    self.assertEqual(argv[argv.index("--vae") + 1], vae_name)
                    self.assertEqual(argv[argv.index("--models") + 1],
                                     str(self.models_dir).replace("\\", "/"))
                    self.assertEqual(argv[argv.index("-i") + 1], str(self.images[ext]))
                    self.assertEqual(argv[argv.index("-o") + 1], str(out_path))
                    self.assertEqual(Path(argv[argv.index("-o") + 1]).suffix.lower(), f".{ext}")
                    for forbidden in ("--crf", "--pix-fmt", "--prompt", "--checkpoint",
                                      "--preview", "--frames", "--ffmpeg", "--ffprobe", "--seed"):
                        self.assertNotIn(forbidden, argv)
                    eff = plan["effective"]
                    self.assertEqual(eff["upscaler_family"], "relayvsr")
                    self.assertEqual(eff["target"], "image")
                    self.assertIs(eff["image"], True)
                    self.assertEqual(eff["formats"], ["png", "jpg", "jpeg", "webp"])
                    self.assertEqual(eff["image_formats"], ["png", "jpg", "jpeg", "webp"])
                    self.assertEqual(eff["image_modes"], ["x2", "x4"])
                    self.assertEqual(eff["scale"], float(scale))
                    self.assertEqual(eff["quant"], "int8")
                    self.assertEqual(eff["detail"], 1.0)
                    self.assertEqual(eff["interval"], 15)
                    self.assertEqual(eff["vae"], vae_name)
                    self.assertEqual(eff["seed"], -1)
                    self.assertIs(eff["device_validated"], False)
                    self.assertIs(eff["relayvsr_image_device_validated"], False)
                    self.assertIs(eff["single_frame"], True)
                    self.assertIsNone(eff["crf"])
                    self.assertIsNone(eff["pix_fmt"])
                    summary = plan["vram_plan"]["summary"]
                    self.assertIn(f"RelayVSR 图像 ×{scale}", summary)
                    self.assertIn("未实机验证", summary)

        # Missing ffmpeg/ffprobe must not block the still-image path.
        plan_no_ff = self._plan(scan=scan, find_tool=lambda _name: "")
        self.assertTrue(plan_no_ff["ok"], plan_no_ff["conflicts"])
        validate_native_relayvsr_image_argv(plan_no_ff["cmd"])
        with patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "find_tool", return_value=""), \
             patch.object(studio, "scan_models_directory", return_value=scan):
            self.assertTrue(studio._plan_readiness(plan_no_ff, "upscale")["ready"])

        # Auto preview/output paths preserve the input image extension.
        with patch.object(studio, "scan_models_directory", return_value=scan), \
             patch.object(studio, "find_tool", return_value=""), \
             patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True):
            auto_jpg = studio.compile_upscale_plan(
                studio.UpscaleReq(input_path=str(self.images["jpg"]), upscaler="relayvsr"),
                self.cfg, self.doc, is_preview=True,
            )
            auto_webp = studio.compile_upscale_plan(
                studio.UpscaleReq(input_path=str(self.images["webp"]), upscaler="relayvsr-x4",
                                  scale=4.0),
                self.cfg, self.doc, out_path_str="<auto>",
            )
        self.assertTrue(auto_jpg["ok"], auto_jpg["conflicts"])
        self.assertEqual(auto_jpg["cmd"][auto_jpg["cmd"].index("-o") + 1],
                         "outputs/upscales/preview.jpg")
        self.assertTrue(auto_webp["ok"], auto_webp["conflicts"])
        self.assertEqual(auto_webp["cmd"][auto_webp["cmd"].index("-o") + 1],
                         "outputs/upscales/output.webp")

    def test_relayvsr_image_alias_filename_path_spaces_modifiers_and_seed_carrier(self):
        scan_bf16 = self._scan(x2_bf16=True, x4=True)
        # Explicit weight filename.
        plan_file = self._plan(
            scan=scan_bf16, upscaler="relayvsr_x2_lightx2v_bf16.safetensors",
            quant="bf16", scale=2.0,
        )
        self.assertTrue(plan_file["ok"], plan_file["conflicts"])
        validate_native_relayvsr_image_argv(plan_file["cmd"])
        self.assertEqual(
            plan_file["cmd"][plan_file["cmd"].index("--upscaler") + 1],
            "relayvsr_x2_lightx2v_bf16.safetensors:x2:quant=bf16",
        )
        self.assertEqual(plan_file["effective"]["quant"], "bf16")

        # Absolute weight path containing spaces + x4 + modifiers stays one argv token.
        spec_arg = (
            f"{str(self.ckpt_x4).replace(chr(92), '/')}:x4:quant=bf16:detail=0.6:"
            "interval=8:seed=7"
        )
        plan_path = self._plan(scan=scan_bf16, upscaler=spec_arg, scale=4.0, quant="int8", seed=-1)
        self.assertTrue(plan_path["ok"], plan_path["conflicts"])
        argv = plan_path["cmd"]
        validate_native_relayvsr_image_argv(argv)
        spec = argv[argv.index("--upscaler") + 1]
        self.assertEqual(spec, spec_arg)
        self.assertEqual(spec.count("seed=7"), 1)
        self.assertNotIn("--seed", argv)
        self.assertEqual(argv[argv.index("--vae") + 1], "relayvsr_flash_vae_x4_fp32.safetensors")
        eff = plan_path["effective"]
        self.assertEqual(eff["quant"], "bf16")
        self.assertEqual(eff["detail"], 0.6)
        self.assertEqual(eff["interval"], 8)
        self.assertEqual(eff["seed"], 7)
        self.assertEqual(eff["scale"], 4.0)
        self.assertEqual(eff["upscaler"], spec)

        # Request fields become spec modifiers; explicit int8 is preserved, seed=0 is a seed.
        plan_req = self._plan(
            scan=scan_bf16, upscaler="relayvsr:x2", scale=2.0, quant="auto",
            detail=0.8, interval=10, seed=0,
        )
        self.assertTrue(plan_req["ok"], plan_req["conflicts"])
        spec_req = plan_req["cmd"][plan_req["cmd"].index("--upscaler") + 1]
        self.assertEqual(
            spec_req,
            "relayvsr_x2_lightx2v_int8_convrot.safetensors:x2:quant=auto:detail=0.8:"
            "interval=10:seed=0",
        )
        self.assertNotIn("--seed", plan_req["cmd"])
        self.assertEqual(plan_req["effective"]["seed"], 0)
        self.assertEqual(plan_req["effective"]["quant"], "auto")

        # `:seed=` modifier overrides req.seed while staying a single carrier.
        plan_seed = self._plan(scan=scan_bf16, upscaler="relayvsr:seed=7", seed=12345)
        self.assertTrue(plan_seed["ok"], plan_seed["conflicts"])
        validate_native_relayvsr_image_argv(plan_seed["cmd"])
        self.assertEqual(plan_seed["cmd"][plan_seed["cmd"].index("--upscaler") + 1],
                         "relayvsr_x2_lightx2v_int8_convrot.safetensors:x2:seed=7")
        self.assertNotIn("--seed", plan_seed["cmd"])
        self.assertEqual(plan_seed["effective"]["seed"], 7)

        # `relayvsr:x4` modifier overrides the default request scale.
        plan_x4mod = self._plan(scan=scan_bf16, upscaler="relayvsr:x4", scale=2.0)
        self.assertTrue(plan_x4mod["ok"], plan_x4mod["conflicts"])
        self.assertEqual(plan_x4mod["effective"]["scale"], 4.0)
        self.assertEqual(plan_x4mod["cmd"][plan_x4mod["cmd"].index("--upscaler") + 1],
                         "relayvsr_x4_lightx2v_bf16.safetensors:x4")

        # Explicit `:vae=` path with spaces materializes as the single --vae token.
        scan_vae_spaces = self._scan(x4=True)
        scan_vae_spaces["available_upscaler_vaes"] = [
            {**rec, "abs_path": str(self.vae_x2), "filename": str(self.vae_x2)}
            if str(rec.get("family")) == "relayvsr" and rec.get("upscale_factor") == 2 else rec
            for rec in scan_vae_spaces["available_upscaler_vaes"]
        ]
        plan_vae = self._plan(
            scan=scan_vae_spaces,
            upscaler=f"relayvsr:x2:vae={str(self.vae_x2).replace(chr(92), '/')}",
        )
        self.assertTrue(plan_vae["ok"], plan_vae["conflicts"])
        validate_native_relayvsr_image_argv(plan_vae["cmd"])
        self.assertEqual(plan_vae["cmd"].count("--vae"), 1)
        spec_vae = plan_vae["cmd"][plan_vae["cmd"].index("--upscaler") + 1]
        self.assertNotIn("vae=", spec_vae)
        self.assertEqual(plan_vae["cmd"][plan_vae["cmd"].index("--vae") + 1],
                         str(self.vae_x2).replace("\\", "/"))

    def test_relayvsr_image_rejections_capability_formats_models_params(self):
        scan_full = self._scan(x4=True)
        legacy_doc = copy.deepcopy(self.doc)
        legacy_doc["capabilities"]["video_upscale"] = copy.deepcopy(VU)
        legacy_seed_doc = copy.deepcopy(self.doc)
        legacy_seed_doc["capabilities"]["video_upscale"] = copy.deepcopy(SEEDVR2_IMAGE_VU)
        seed_only_models_doc = copy.deepcopy(self.doc)
        seed_only_models_doc["capabilities"]["video_upscale"] = copy.deepcopy(RELAY_IMAGE_VU)
        seed_only_models_doc["capabilities"]["video_upscale"]["models"] = ["seedvr2-3b"]
        png_only_doc = copy.deepcopy(self.doc)
        png_only_doc["capabilities"]["video_upscale"]["relayvsr_image_formats"] = ["png"]
        modes_x2_doc = copy.deepcopy(self.doc)
        modes_x2_doc["capabilities"]["video_upscale"]["relayvsr_image_modes"] = [2]
        limited_mod_doc = copy.deepcopy(self.doc)
        limited_mod_doc["capabilities"]["video_upscale"]["relayvsr_image_modifiers"] = [
            "x2", "x4", "quant", "vae", "seed",
        ]
        no_image_contract_doc = copy.deepcopy(self.doc)
        no_image_contract_doc["capabilities"]["video_upscale"]["relayvsr_image"] = False
        bad_formats_doc = copy.deepcopy(self.doc)
        bad_formats_doc["capabilities"]["video_upscale"].pop("relayvsr_image_formats")

        cases = [
            ("old_engine_no_image", dict(doc=legacy_doc, upscaler="relayvsr"),
             "rocm_video_upscale_input"),
            ("legacy_seedvr2_engine_relay_image", dict(doc=legacy_seed_doc, upscaler="relayvsr"),
             "rocm_video_upscale_input"),
            ("seed_only_models", dict(doc=seed_only_models_doc), "rocm_video_upscale_engine"),
            ("relayvsr_image_false", dict(doc=no_image_contract_doc), "rocm_video_upscale_input"),
            ("missing_image_formats", dict(doc=bad_formats_doc), "rocm_video_upscale_input"),
            ("format_subset_jpg", dict(doc=png_only_doc, input_path=str(self.images["jpg"])),
             "rocm_video_upscale_input"),
            ("bmp_unsupported", dict(input_path=str(self.bmp)), "rocm_video_upscale_input"),
            ("missing_x2_ckpt", dict(scan=self._scan(x2=False, x4=True)),
             "upscaler_ckpt_missing"),
            ("missing_x2_vae", dict(scan=self._scan(x2_vae=False, x4=True)),
             "upscaler_vae_missing"),
            ("x4_missing_ckpt", dict(scan=self._scan(x4=False), upscaler="relayvsr-x4",
                                     scale=4.0), "upscaler_ckpt_missing"),
            ("x4_missing_vae", dict(scan=self._scan(x4=True, x4_vae=False),
                                    upscaler="relayvsr-x4", scale=4.0), "upscaler_vae_missing"),
            ("x4_mode_not_declared", dict(doc=modes_x2_doc, upscaler="relayvsr-x4", scale=4.0),
             "rocm_video_upscale_scale"),
            ("scale_1", dict(scale=1.0), "rocm_video_upscale_scale"),
            ("scale_3", dict(scale=3.0), "rocm_video_upscale_scale"),
            ("scale_8", dict(scale=8.0), "rocm_video_upscale_scale"),
            ("x4_alias_scale2", dict(upscaler="relayvsr-x4", scale=2.0),
             "rocm_video_upscale_scale"),
            ("x2_alias_scale4", dict(upscaler="relayvsr-x2", scale=4.0),
             "rocm_video_upscale_scale"),
            ("weight_x2_with_x4_mod", dict(upscaler="relayvsr_x2_lightx2v_int8_convrot.safetensors:x4",
                                           scale=4.0), "rocm_video_upscale_scale"),
            ("bad_scale_mod", dict(upscaler="relayvsr:x8", scale=8.0),
             "rocm_video_upscale_scale"),
            ("duplicate_scale_mod", dict(upscaler="relayvsr:x2:x4"),
             "rocm_video_upscale_scale"),
            ("prequant_bf16", dict(quant="bf16"), "upscaler_prequant_no_bf16"),
            ("quant_fp16", dict(quant="fp16"), "rocm_video_upscale_quant"),
            ("quant_invalid", dict(upscaler="relayvsr:quant=whatever"),
             "rocm_video_upscale_quant"),
            ("detail_high", dict(detail=1.5), "rocm_video_upscale_detail"),
            ("detail_low", dict(upscaler="relayvsr:detail=-0.1"),
             "rocm_video_upscale_detail"),
            ("interval_zero", dict(interval=0), "rocm_video_upscale_interval"),
            ("interval_bad", dict(upscaler="relayvsr:interval=abc"),
             "rocm_video_upscale_interval"),
            ("seed_negative_req", dict(seed=-2), "rocm_video_upscale_seed"),
            ("seed_negative_mod", dict(upscaler="relayvsr:seed=-1"),
             "rocm_video_upscale_seed"),
            ("unknown_modifier", dict(upscaler="relayvsr:foo=bar"),
             "rocm_video_upscale_modifier"),
            ("duplicate_modifier", dict(upscaler="relayvsr:detail=0.5:detail=0.6"),
             "rocm_video_upscale_modifier"),
            ("empty_modifier", dict(upscaler="relayvsr::x2"),
             "rocm_video_upscale_modifier"),
            ("limited_cap_modifier", dict(doc=limited_mod_doc, upscaler="relayvsr:detail=0.5"),
             "rocm_video_upscale_modifier"),
            ("unsupported_engine", dict(upscaler="relayvsr-7b"),
             "rocm_video_upscale_engine"),
            ("seven_b", dict(scan=self._scan(seed7=True), upscaler="seedvr2-7b"),
             "rocm_video_upscale_engine"),
            ("color_fix", dict(color_fix="wavelet"), "rocm_video_upscale_seedvr2"),
            ("batch_size", dict(batch_size=5), "rocm_video_upscale_seedvr2"),
            ("overlap", dict(overlap=0), "rocm_video_upscale_seedvr2"),
            ("tile", dict(tile=512), "rocm_video_upscale_seedvr2"),
            ("tile_overlap", dict(tile_overlap=32), "rocm_video_upscale_seedvr2"),
            ("noise", dict(noise=0.5), "rocm_video_upscale_seedvr2"),
            ("crf", dict(crf=18), "rocm_video_upscale_format"),
            ("pix_fmt", dict(pix_fmt="yuv444p"), "rocm_video_upscale_format"),
            ("gpu_limit", dict(gpu_limit=75), "rocm_video_upscale_gpu_limit"),
            ("extra_preview", dict(extra_args="--preview on"), "rocm_video_upscale_extra"),
            ("extra_prompt", dict(extra_args="--prompt hi"), "rocm_video_upscale_extra"),
            ("extra_checkpoint", dict(extra_args="--checkpoint x.safetensors"),
             "rocm_video_upscale_extra"),
            ("image_to_video_out", dict(out_path=self.out_dir / "out.mp4"),
             "rocm_video_upscale_output"),
            ("image_to_gif_out", dict(out_path=self.out_dir / "out.gif"),
             "rocm_video_upscale_output"),
            ("same_output", dict(out_path=self.image), "rocm_video_upscale_output"),
            ("missing_input_file", dict(input_path=str(self.media_dir / "missing.png")),
             "upscale_input_not_found"),
            ("dash_input", dict(input_path="--evil.png"), "rocm_video_upscale_input"),
        ]
        for name, kwargs, cid in cases:
            with self.subTest(name=name, cid=cid):
                plan = self._plan(scan=kwargs.pop("scan", scan_full), **kwargs)
                self._assert_blocked(plan, cid)

        hit_old = self._assert_blocked(
            self._plan(scan=scan_full, doc=legacy_doc, upscaler="relayvsr"),
            "rocm_video_upscale_input",
        )
        self.assertIn("RelayVSR", hit_old["message"])
        self.assertIn("图片", hit_old["message"])
        self.assertIn("relayvsr_image", hit_old["message"])
        hit_mix = self._assert_blocked(
            self._plan(scan=scan_full, out_path=self.out_dir / "out.mp4"),
            "rocm_video_upscale_output",
        )
        self.assertIn("不能输出视频文件", hit_mix["message"])
        hit_7b = self._assert_blocked(
            self._plan(scan=self._scan(seed7=True), upscaler="seedvr2-7b"),
            "rocm_video_upscale_engine",
        )
        self.assertIn("7B", hit_7b["message"])
        self.assertIn("图像", hit_7b["message"])
        hit_x4vae = self._assert_blocked(
            self._plan(scan=self._scan(x4=True, x4_vae=False), upscaler="relayvsr-x4", scale=4.0),
            "upscaler_vae_missing",
        )
        self.assertIn("RelayVSR ×4", hit_x4vae["message"])
        hit_fmt = self._assert_blocked(
            self._plan(scan=scan_full, doc=png_only_doc, input_path=str(self.images["jpg"])),
            "rocm_video_upscale_input",
        )
        self.assertIn("图像格式", hit_fmt["message"])
        # Video input with image output is rejected by the RelayVSR video route (mutual exclusion);
        # the legacy video compiler reports the conflict without stripping its argv like image plans.
        vid_to_img = self._plan(
            scan=scan_full, input_path=str(self.video),
            out_path=self.out_dir / "video_out.png",
        )
        self.assertIn("rocm_video_upscale_output", self._conflict_ids(vid_to_img))
        self.assertFalse(vid_to_img["ok"])
        self.assertFalse(studio._plan_readiness(vid_to_img, "upscale")["ready"])
        empty_input = self._plan(scan=scan_full, input_path="")
        self.assertIn("upscale_input_missing", self._conflict_ids(empty_input))
        self.assertFalse(empty_input["ok"])
        self.assertFalse(studio._plan_readiness(empty_input, "upscale")["ready"])
        hit_crf = self._assert_blocked(
            self._plan(scan=scan_full, crf=18), "rocm_video_upscale_format",
        )
        self.assertIn("CRF", hit_crf["message"])
        hit_pix = self._assert_blocked(
            self._plan(scan=scan_full, pix_fmt="yuv444p"), "rocm_video_upscale_format",
        )
        self.assertIn("像素格式", hit_pix["message"])

    def test_capability_gate_legacy_new_and_mixed_engines(self):
        legacy_relay = copy.deepcopy(self.doc)
        legacy_relay["capabilities"]["video_upscale"] = copy.deepcopy(VU)
        legacy_seed = copy.deepcopy(self.doc)
        legacy_seed["capabilities"]["video_upscale"] = copy.deepcopy(SEEDVR2_IMAGE_VU)
        new_relay_only = copy.deepcopy(self.doc)
        relay_only_vu = copy.deepcopy(VU)
        relay_only_vu.update({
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
        })
        new_relay_only["capabilities"]["video_upscale"] = relay_only_vu

        self.assertIs(rp._rocm_video_upscale_capability(legacy_relay),
                      legacy_relay["capabilities"]["video_upscale"])
        self.assertTrue(studio._rocm_workflow_supported(legacy_relay["capabilities"], "upscale"))
        self.assertIsNone(rp._rocm_relayvsr_image_contract(
            legacy_relay["capabilities"]["video_upscale"]))

        self.assertIs(rp._rocm_video_upscale_capability(legacy_seed),
                      legacy_seed["capabilities"]["video_upscale"])
        self.assertIsNone(rp._rocm_relayvsr_image_contract(
            legacy_seed["capabilities"]["video_upscale"]))
        self.assertIsNotNone(rp._rocm_seedvr2_image_contract(
            legacy_seed["capabilities"]["video_upscale"]))

        self.assertIs(rp._rocm_video_upscale_capability(self.doc),
                      self.doc["capabilities"]["video_upscale"])
        contract = rp._rocm_relayvsr_image_contract(self.doc["capabilities"]["video_upscale"])
        self.assertIsNotNone(contract)
        self.assertEqual(contract["formats"], ["png", "jpg", "jpeg", "webp"])
        self.assertEqual(contract["modes"], [2, 4])
        self.assertEqual(contract["modifiers"],
                         ["x2", "x4", "quant", "detail", "interval", "vae", "seed"])
        self.assertIs(contract["device_validated"], False)
        self.assertIs(contract["single_frame"], True)
        self.assertIs(rp._rocm_video_upscale_capability(new_relay_only),
                      new_relay_only["capabilities"]["video_upscale"])
        self.assertIsNotNone(rp._rocm_relayvsr_image_contract(
            new_relay_only["capabilities"]["video_upscale"]))
        self.assertIsNone(rp._rocm_seedvr2_contract(
            new_relay_only["capabilities"]["video_upscale"]))

        # Image=true with an incomplete relayvsr_image stays closed for relay-only engines,
        # but a valid SeedVR2 contract on the same mixed engine keeps working.
        for mutate in (
            {"relayvsr_image": False},
            {"relayvsr_image_modes": []},
            {"relayvsr_image_formats": []},
            {"image": "yes"},
        ):
            bad = copy.deepcopy(self.doc)
            bad["capabilities"]["video_upscale"].update(mutate)
            bad["capabilities"]["video_upscale"]["seedvr2"] = False
            bad["capabilities"]["video_upscale"]["models"] = ["relayvsr"]
            self.assertIsNone(rp._rocm_video_upscale_capability(bad), mutate)
        for mutate in (
            {"relayvsr_image": False},
            {"relayvsr_image_modes": []},
            {"relayvsr_image_formats": []},
        ):
            mixed_bad = copy.deepcopy(self.doc)
            mixed_bad["capabilities"]["video_upscale"].update(mutate)
            self.assertIs(rp._rocm_video_upscale_capability(mixed_bad),
                          mixed_bad["capabilities"]["video_upscale"], mutate)
            self.assertIsNone(rp._rocm_relayvsr_image_contract(
                mixed_bad["capabilities"]["video_upscale"]), mutate)
            mixed_scan = self._scan(x4=True)
            mixed_relay = self._plan(scan=mixed_scan, doc=mixed_bad, upscaler="relayvsr")
            self._assert_blocked(mixed_relay, "rocm_video_upscale_input")
            mixed_seed = self._plan(scan=mixed_scan, doc=mixed_bad, upscaler="seedvr2-3b",
                                    scale=2.0)
            self.assertTrue(mixed_seed["ok"], mixed_seed["conflicts"])

        # image=false + relayvsr_image=true keeps legacy capability but no image contract.
        odd = copy.deepcopy(legacy_relay)
        odd["capabilities"]["video_upscale"]["relayvsr_image"] = True
        self.assertIsNotNone(rp._rocm_video_upscale_capability(odd))
        self.assertIsNone(rp._rocm_relayvsr_image_contract(
            odd["capabilities"]["video_upscale"]))

        # Legacy SeedVR2 engine keeps SeedVR2 still-image and video routes; relay image rejected.
        legacy_scan = self._scan(x4=True)
        with patch.object(studio, "scan_models_directory", return_value=legacy_scan), \
             patch.object(studio, "find_tool", side_effect=lambda n: self.ffmpeg if n == "ffmpeg" else self.ffprobe), \
             patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True):
            seed_img = studio.compile_upscale_plan(
                studio.UpscaleReq(input_path=str(self.image), upscaler="seedvr2-3b", scale=2.0),
                self.cfg, legacy_seed, out_path_str=str(self.out_dir / "seed.png"),
            )
            seed_vid = studio.compile_upscale_plan(
                studio.UpscaleReq(input_path=str(self.video), upscaler="seedvr2-3b", scale=2.0),
                self.cfg, legacy_seed, out_path_str=str(self.out_dir / "seed.mp4"),
            )
        self.assertTrue(seed_img["ok"], seed_img["conflicts"])
        self.assertEqual(seed_img["effective"]["target"], "image")
        self.assertIn("SeedVR2 3B 图像 ×2", seed_img["vram_plan"]["summary"])
        self.assertTrue(seed_vid["ok"], seed_vid["conflicts"])
        self.assertIn("--ffmpeg", seed_vid["cmd"])
        legacy_relay_img = self._plan(scan=legacy_scan, doc=legacy_seed, upscaler="relayvsr")
        self._assert_blocked(legacy_relay_img, "rocm_video_upscale_input")

        # New engine: relay image x2/x4, seedvr2 image, relay video and seedvr2 video all work.
        new_scan = self._scan(x4=True)
        for upscaler, scale in (("relayvsr", 2.0), ("relayvsr-x4", 4.0)):
            with self.subTest(upscaler=upscaler):
                p = self._plan(scan=new_scan, upscaler=upscaler, scale=scale)
                self.assertTrue(p["ok"], p["conflicts"])
                validate_native_relayvsr_image_argv(p["cmd"])
        relay_video = self._plan(
            scan=new_scan, input_path=str(self.video), out_path=self.out_dir / "relay out.mp4",
            upscaler="relayvsr", detail=0.75, interval=10, seed=42,
        )
        self.assertTrue(relay_video["ok"], relay_video["conflicts"])
        self.assertEqual(relay_video["effective"]["upscaler_family"], "relayvsr")
        self.assertNotIn("target", relay_video["effective"])
        self.assertIn("--ffmpeg", relay_video["cmd"])
        seed_video_new = self._plan(
            scan=new_scan, input_path=str(self.video), out_path=self.out_dir / "seed out.mp4",
            upscaler="seedvr2-3b", scale=2.0,
        )
        self.assertTrue(seed_video_new["ok"], seed_video_new["conflicts"])
        self.assertEqual(seed_video_new["effective"]["upscaler_family"], "seedvr2")
        seed_image_new = self._plan(
            scan=new_scan, upscaler="seedvr2-3b", scale=2.0,
            out_path=self.out_dir / "seed new.png",
        )
        self.assertTrue(seed_image_new["ok"], seed_image_new["conflicts"])
        self.assertIn("SeedVR2 3B 图像 ×2", seed_image_new["vram_plan"]["summary"])
        video_no_ff = self._plan(
            scan=new_scan, input_path=str(self.video), out_path=self.out_dir / "no ff.mp4",
            find_tool=lambda _name: "",
        )
        self.assertTrue({"rocm_video_upscale_ffmpeg", "rocm_video_upscale_ffprobe"}
                        <= self._conflict_ids(video_no_ff))

        # Mixed engine without seedvr2_image keeps RelayVSR image while SeedVR2 image rejects.
        mixed_doc = copy.deepcopy(self.doc)
        mixed_doc["capabilities"]["video_upscale"]["seedvr2_image"] = False
        mixed_relay = self._plan(scan=new_scan, doc=mixed_doc, upscaler="relayvsr")
        self.assertTrue(mixed_relay["ok"], mixed_relay["conflicts"])
        mixed_seed = self._plan(scan=new_scan, doc=mixed_doc, upscaler="seedvr2-3b")
        self._assert_blocked(mixed_seed, "rocm_video_upscale_input")

    def test_relayvsr_image_status_readiness_and_seedvr2_fields_preserved(self):
        scan = self._scan(x4=True)
        rp._rocm_image_status(scan, self.doc["capabilities"])
        self.assertTrue(scan["rocm_relayvsr_image_supported"])
        self.assertEqual(scan["rocm_relayvsr_image_formats"], ["png", "jpg", "jpeg", "webp"])
        self.assertEqual(scan["rocm_relayvsr_image_modes"], ["x2", "x4"])
        self.assertEqual(scan["rocm_relayvsr_image_scales"], [2, 4])
        self.assertEqual(
            scan["rocm_relayvsr_image_modifiers"],
            ["x2", "x4", "quant", "detail", "interval", "vae", "seed"],
        )
        self.assertIs(scan["rocm_relayvsr_image_device_validated"], False)
        self.assertEqual(scan["rocm_relayvsr_image_missing"], [])
        self.assertEqual(scan["rocm_relayvsr_image_ready_scales"], [2, 4])
        self.assertTrue(scan["rocm_relayvsr_image_ready"])
        self.assertTrue(scan["relayvsr_image_ready"])
        self.assertTrue(scan["ready_for_relayvsr_image"])
        self.assertTrue(scan["ready_for_upscale"])
        # Existing SeedVR2 fields remain intact on the mixed new engine.
        self.assertTrue(scan["rocm_seedvr2_supported"])
        self.assertTrue(scan["rocm_seedvr2_ready"])
        self.assertTrue(scan["rocm_seedvr2_image_supported"])
        self.assertTrue(scan["rocm_seedvr2_image_ready"])
        self.assertTrue(scan["ready_for_seedvr2_3b_image"])
        self.assertEqual(scan["rocm_seedvr2_image_formats"], ["png", "jpg", "jpeg", "webp"])
        self.assertEqual(scan["rocm_seedvr2_image_modes"], ["x2"])

        no_x4 = self._scan(x4=False)
        rp._rocm_image_status(no_x4, self.doc["capabilities"])
        self.assertEqual(no_x4["rocm_relayvsr_image_ready_scales"], [2])
        self.assertTrue(no_x4["rocm_relayvsr_image_ready"])
        self.assertIn("checkpoint:relayvsr-x4", no_x4["rocm_relayvsr_image_missing"])

        no_x4_vae = self._scan(x4=True, x4_vae=False)
        rp._rocm_image_status(no_x4_vae, self.doc["capabilities"])
        self.assertEqual(no_x4_vae["rocm_relayvsr_image_ready_scales"], [2])
        self.assertIn("vae:relayvsr-x4", no_x4_vae["rocm_relayvsr_image_missing"])

        none_ready = self._scan(x2=False, x2_vae=False, x4=False, x4_vae=False)
        rp._rocm_image_status(none_ready, self.doc["capabilities"])
        self.assertEqual(none_ready["rocm_relayvsr_image_ready_scales"], [])
        self.assertFalse(none_ready["rocm_relayvsr_image_ready"])
        self.assertFalse(none_ready["ready_for_relayvsr_image"])
        self.assertIn("checkpoint:relayvsr-x2", none_ready["rocm_relayvsr_image_missing"])

        legacy_caps = copy.deepcopy(self.doc["capabilities"])
        legacy_caps["video_upscale"] = copy.deepcopy(VU)
        legacy_scan = self._scan(x4=True)
        rp._rocm_image_status(legacy_scan, legacy_caps)
        self.assertFalse(legacy_scan["rocm_relayvsr_image_supported"])
        self.assertFalse(legacy_scan["rocm_relayvsr_image_ready"])
        self.assertFalse(legacy_scan["ready_for_relayvsr_image"])
        self.assertEqual(legacy_scan["rocm_relayvsr_image_formats"], [])
        self.assertEqual(legacy_scan["rocm_relayvsr_image_modes"], [])
        self.assertIn("capabilities.relayvsr_image", legacy_scan["rocm_relayvsr_image_missing"])

        limited = copy.deepcopy(self.doc["capabilities"])
        limited["video_upscale"]["relayvsr_image_modes"] = [2]
        limited_scan = self._scan(x4=True)
        rp._rocm_image_status(limited_scan, limited)
        self.assertEqual(limited_scan["rocm_relayvsr_image_modes"], ["x2"])
        self.assertEqual(limited_scan["rocm_relayvsr_image_ready_scales"], [2])

        seed_only_models = copy.deepcopy(self.doc["capabilities"])
        seed_only_models["video_upscale"]["models"] = ["seedvr2-3b"]
        seed_only_scan = self._scan(x4=True)
        rp._rocm_image_status(seed_only_scan, seed_only_models)
        self.assertFalse(seed_only_scan["rocm_relayvsr_image_supported"])
        self.assertIn("video_upscale.models:relayvsr", seed_only_scan["rocm_relayvsr_image_missing"])

    def test_relayvsr_image_worker_naming_argv_and_meta(self):
        for upscaler, scale, scan, name_re, spec_tail in (
            ("relayvsr", 2.0, self._scan(x2=True), r"^up_relayvsr_\d{4}_\d{6}_2x\.png$", "x2"),
            ("relayvsr-x4", 4.0, self._scan(x4=True), r"^up_relayvsr_\d{4}_\d{6}_4x\.png$", "x4"),
        ):
            with self.subTest(upscaler=upscaler):
                captured = []

                def fake_run(cmd, **kwargs):
                    captured.append({"cmd": list(cmd), "kwargs": kwargs})
                    Path(cmd[cmd.index("-o") + 1]).write_bytes(b"upscaled png")
                    return 0

                with tempfile.TemporaryDirectory() as root:
                    out_root = Path(root)
                    (out_root / "upscales").mkdir()
                    req = studio.UpscaleReq(
                        input_path=str(self.images["jpg"]), upscaler=upscaler, scale=scale,
                        quant="int8", detail=0.75, interval=10, seed=-1,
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

                    self.assertRegex(result["name"], name_re)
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
                    self.assertEqual(meta["upscaler_family"], "relayvsr")
                    self.assertEqual(meta["size"], "640x360")
                    self.assertEqual(meta["seed"], 12345)
                    self.assertEqual(meta["requested_seed"], -1)
                    self.assertEqual(meta["params"]["detail"], 0.75)
                    self.assertEqual(meta["params"]["interval"], 10)
                    self.assertEqual(meta["params"]["seed"], -1)

                self.assertEqual(len(captured), 1)
                argv = captured[0]["cmd"]
                validate_native_relayvsr_image_argv(argv)
                spec = argv[argv.index("--upscaler") + 1]
                self.assertTrue(spec.startswith("relayvsr_"), spec)
                self.assertIn(f":{spec_tail}:detail=0.75:interval=10:seed=12345", spec)
                self.assertEqual(argv[argv.index("-i") + 1], str(self.images["jpg"]))
                self.assertEqual(argv[argv.index("-o") + 1], str(out_path))
                self.assertNotIn("--seed", argv)
                self.assertNotIn("--ffmpeg", argv)
                self.assertNotIn("--crf", argv)

    def test_relayvsr_image_preview_cmd_and_compile_plan(self):
        scan = self._scan(x4=True)
        with patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "find_tool", return_value=""), \
             patch.object(studio, "scan_models_directory", return_value=scan):
            plan = studio._preview_render_plan(
                studio.PreviewCmdReq(task="upscale", params={
                    "input_path": str(self.image), "upscaler": "relayvsr-x4", "scale": 4,
                    "quant": "int8", "detail": 0.8, "interval": 12, "seed": 42,
                }), self.cfg, self.doc,
            )
        self.assertTrue(plan["readiness"]["ready"], plan["readiness"])
        self.assertFalse(plan["has_errors"], plan["conflicts"])
        self.assertNotIn("cmd", plan)
        display_argv = shlex.split(plan["cmd_display"])
        validate_native_relayvsr_image_argv(display_argv)
        self.assertEqual(plan["effective"]["upscaler_family"], "relayvsr")
        self.assertEqual(plan["effective"]["target"], "image")
        self.assertEqual(plan["effective"]["scale"], 4.0)
        self.assertEqual(plan["effective"]["device_validated"], False)
        self.assertEqual(plan["effective"]["relayvsr_image_device_validated"], False)
        self.assertIn("--upscaler", plan["cmd_display"])
        self.assertIn("--vae", plan["cmd_display"])
        self.assertIn("--models", plan["cmd_display"])
        self.assertIn("RelayVSR 图像 ×4", plan["vram_plan"]["summary"])
        for forbidden in ("--crf", "--pix-fmt", "--preview", "--prompt", "--checkpoint",
                          "--frames", "--spill-dir", "--gpu-limit", "--ffmpeg", "--ffprobe"):
            self.assertNotIn(forbidden, plan["cmd_display"])

        compile_plan = self._plan(scan=scan, upscaler="relayvsr-x4", scale=4.0,
                                  detail=0.8, interval=12, seed=42)
        self.assertTrue(compile_plan["ok"], compile_plan["conflicts"])
        validate_native_relayvsr_image_argv(compile_plan["cmd"])
        self.assertEqual(
            compile_plan["cmd"][compile_plan["cmd"].index("--upscaler") + 1],
            "relayvsr_x4_lightx2v_bf16.safetensors:x4:detail=0.8:interval=12:seed=42",
        )


if __name__ == "__main__":
    unittest.main()
