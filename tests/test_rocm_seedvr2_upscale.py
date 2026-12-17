"""ROCm standalone SeedVR2 3B video upscale: capability gate, spec/argv compilation and readiness."""
import copy
import json
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import app as studio
from studio.compilers import rocm_pipelines as rp
from studio.services import generation_runner as gr
from tests.test_rocm_upscale import FORBIDDEN_FLAGS, VU


SEEDVR2_VU = copy.deepcopy(VU)
SEEDVR2_VU.update({
    "models": ["relayvsr", "seedvr2-3b"],
    "seedvr2": True,
    "seedvr2_models": ["seedvr2-3b"],
    "seedvr2_scales": [2],
    "seedvr2_weights": ["int8_convrot", "bf16"],
    "seedvr2_quant": ["auto", "int8", "bf16"],
    "seedvr2_color_fix": ["lab", "wavelet", "adain", "off"],
    "seedvr2_device_validated": False,
})

ALLOWED_SEEDVR2_FLAGS = {
    "--models", "-i", "--input", "--upscaler", "-o", "--output", "--out",
    "--vae", "--device", "--seed", "--vram-budget", "--ram-budget", "--ffmpeg",
    "--ffprobe", "--crf", "--pix-fmt",
}
SINGLE_SEEDVR2_FLAGS = {
    "-i", "--input", "--upscaler", "-o", "--output", "--out", "--vae", "--device",
    "--seed", "--vram-budget", "--ram-budget", "--ffmpeg", "--ffprobe", "--crf", "--pix-fmt",
}
SEEDVR2_MODIFIER_KEYS = {"quant", "vae", "color-fix", "batch", "overlap", "tile", "tile-overlap", "noise", "seed"}


def validate_native_seedvr2_argv(argv):
    """Mirror the native standalone SeedVR2 parser whitelist without executing anything."""
    assert argv and argv[0]
    assert argv[1] == "render", argv[:2]
    seen = set()
    spec_mod_keys = set()
    i = 2
    while i < len(argv):
        key = argv[i]
        assert key.startswith("-"), f"unexpected positional argv token: {key!r}"
        assert key in ALLOWED_SEEDVR2_FLAGS, f"unsupported native option: {key}"
        assert i + 1 < len(argv), f"missing value for {key}"
        val = argv[i + 1]
        assert not val.startswith("--"), f"missing value for {key}: {val!r}"
        if key in SINGLE_SEEDVR2_FLAGS:
            assert key not in seen, f"duplicate {key}"
            seen.add(key)
        if key == "--upscaler":
            tokens = val.split(":")
            assert tokens[0], val
            for tok in tokens[1:]:
                if tok in ("x2",):
                    continue
                assert "=" in tok, f"unknown modifier {tok!r}"
                mk, mv = tok.split("=", 1)
                assert mk in SEEDVR2_MODIFIER_KEYS, mk
                assert mk not in spec_mod_keys, f"duplicate modifier {mk}"
                spec_mod_keys.add(mk)
                if mk == "quant":
                    assert mv in {"auto", "int8", "bf16"}
                elif mk == "color-fix":
                    assert mv in {"lab", "wavelet", "adain", "off"}
                elif mk == "batch":
                    b = int(mv)
                    assert b == 0 or (b >= 1 and (b - 1) % 4 == 0)
                elif mk == "overlap":
                    assert int(mv) >= 0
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
    # Native parser rejects both carriers together: each parameter has at most one carrier.
    assert not ("--seed" in seen and "seed" in spec_mod_keys), \
        "seed given twice: --seed and :seed= are mutually exclusive"
    assert not ("--vae" in seen and "vae" in spec_mod_keys), \
        "vae given twice: --vae and :vae= are mutually exclusive"
    out = argv[argv.index("-o") + 1]
    assert out.lower().endswith(".mp4")
    assert not (FORBIDDEN_FLAGS & set(argv))


class RocmSeedVr2UpscaleTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.models_dir = self.root / "模型 目录"
        self.models_dir.mkdir(parents=True)
        self.video_dir = self.root / "素材 目录"
        self.video_dir.mkdir(parents=True)
        self.video = self.video_dir / "clip with space.mp4"
        self.video.write_bytes(b"fake video container")
        self.image = self.video_dir / "still image.png"
        self.image.write_bytes(b"fake png")
        self.out_dir = self.root / "输出 目录"
        self.out_dir.mkdir(parents=True)
        self.out_path = self.out_dir / "out with space.mp4"
        self.tela = self.root / "bin 目录" / "tela"
        self.tela.parent.mkdir(parents=True)
        self.tela.write_bytes(b"fake tela")
        self.ffmpeg = str(self.root / "工具 目录" / "ffmpeg")
        self.ffprobe = str(self.root / "工具 目录" / "ffprobe")
        self.ckpt_3b = self.models_dir / "diffusion_models" / "seedvr2_3b_int8_convrot.safetensors"
        self.ckpt_3b_bf16 = self.root / "路径 含空格" / "seedvr2_3b_bf16.safetensors"
        self.ckpt_3b_nested = self.root / "路径 含空格" / "嵌套 权重" / "seedvr2_3b_bf16.safetensors"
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
                "video_upscale": copy.deepcopy(SEEDVR2_VU),
            },
        }

    def tearDown(self):
        self._tmp.cleanup()

    def _scan(self, *, seed3=True, seed3_bf16=False, nested=False, seed7=False, seed_vae=True,
              vae_in_spaces=False, relay=True, relay_vae=True, vae_override_path=None):
        upscalers = []
        if relay:
            upscalers.append({
                "filename": "relayvsr_x2_lightx2v_int8_convrot.safetensors",
                "abs_path": str(self.relay_ckpt), "family": "relayvsr", "variant": "x2",
                "scale_factor": 2, "precision": "int8", "supports_bf16_optout": False,
                "compatible": True, "from_fallback": False, "folder": "diffusion_models",
            })
        if seed3_bf16:
            path = (self.ckpt_3b_nested if nested else self.ckpt_3b_bf16)
            filename = ("嵌套 权重/seedvr2_3b_bf16.safetensors" if nested else "seedvr2_3b_bf16.safetensors")
            upscalers.append({
                "filename": filename, "abs_path": str(path), "family": "seedvr2", "variant": "3b",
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
        if vae_override_path:
            vaes.append({
                "filename": "seedvr2_ema_vae_fp16.safetensors", "abs_path": str(vae_override_path),
                "family": "seedvr2", "upscale_factor": 2, "from_fallback": True,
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
        req_data = {
            "input_path": str(self.video), "upscaler": "seedvr2-3b", "scale": 2.0,
            "quant": "int8", "detail": 1.0, "interval": 15, "seed": -1,
        }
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

    def _assert_ready(self, plan):
        with patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "find_tool", side_effect=lambda name: self.ffmpeg if name == "ffmpeg" else self.ffprobe):
            self.assertTrue(studio._plan_readiness(plan, "upscale")["ready"], plan)

    def _assert_blocked(self, plan, cid):
        self.assertIn(cid, self._conflict_ids(plan), plan["conflicts"])
        self.assertFalse(plan["ok"])
        self.assertEqual(plan["cmd"], [])
        self.assertFalse(studio._plan_readiness(plan, "upscale")["ready"], plan["conflicts"])
        with self.assertRaises(RuntimeError):
            studio._raise_if_plan_blocked(plan)
        hit = next(c for c in plan["conflicts"] if c["id"] == cid)
        self.assertTrue(hit["message"].strip())

    def test_capability_contract_old_relay_and_new_seedvr2(self):
        self.assertIs(rp._rocm_video_upscale_capability(self.doc), self.doc["capabilities"]["video_upscale"])
        self.assertTrue(studio._rocm_workflow_supported(self.doc["capabilities"], "upscale"))
        # Old relay-only engine still passes.
        old_doc = copy.deepcopy(self.doc)
        old_doc["capabilities"]["video_upscale"] = copy.deepcopy(VU)
        self.assertIs(rp._rocm_video_upscale_capability(old_doc), old_doc["capabilities"]["video_upscale"])
        # Malformed/seedvr2 declarations without a usable 3B contract stay closed.
        for missing in ("seedvr2_models", "seedvr2_scales"):
            bad = copy.deepcopy(self.doc)
            bad["capabilities"]["video_upscale"].pop(missing)
            self.assertIsNone(rp._rocm_video_upscale_capability(bad), missing)
            self.assertFalse(studio._rocm_workflow_supported(bad["capabilities"], "upscale"))
        for malformed in (
            {"seedvr2_models": ["seedvr2-7b"]},
            {"seedvr2_scales": [4]},
            {"seedvr2_models": []},
            {"seedvr2_scales": []},
            {"seedvr2": True, "seedvr2_models": ["seedvr2-3b"], "seedvr2_scales": [2], "chained": True},
        ):
            bad = copy.deepcopy(self.doc)
            bad["capabilities"]["video_upscale"].update(malformed)
            if malformed.get("seedvr2") is True and malformed.get("chained") is True:
                pass
            self.assertIsNone(rp._rocm_video_upscale_capability(bad), malformed)

    def test_seedvr2_alias_bare_filename_and_spaced_path_argv(self):
        scan = self._scan()
        for alias in ("seedvr2", "seedvr2-3b", "seedvr2_3b"):
            with self.subTest(alias=alias):
                plan = self._plan(scan=scan, upscaler=alias)
                self.assertTrue(plan["ok"], plan["conflicts"])
                self._assert_ready(plan)
                argv = plan["cmd"]
                validate_native_seedvr2_argv(argv)
                self.assertEqual(argv.count("--upscaler"), 1)
                spec = argv[argv.index("--upscaler") + 1]
                self.assertEqual(spec, "seedvr2_3b_int8_convrot.safetensors:x2")
                self.assertEqual(argv[argv.index("--vae") + 1], "seedvr2_ema_vae_fp16.safetensors")
                self.assertEqual(argv[argv.index("-i") + 1], str(self.video))
                self.assertEqual(argv[argv.index("--models") + 1], str(self.models_dir).replace("\\", "/"))
        bare = self._plan(scan=scan, upscaler="seedvr2_3b_int8_convrot.safetensors")
        self.assertTrue(bare["ok"], bare["conflicts"])
        self.assertEqual(bare["cmd"][bare["cmd"].index("--upscaler") + 1],
                         "seedvr2_3b_int8_convrot.safetensors:x2")

        # Nested/fallback weights and VAEs with spaces stay a single argv token.
        scan_spaces = self._scan(seed3=False, seed3_bf16=True, nested=True, vae_in_spaces=True)
        plan_spaces = self._plan(scan=scan_spaces, upscaler=str(self.ckpt_3b_nested))
        self.assertTrue(plan_spaces["ok"], plan_spaces["conflicts"])
        argv = plan_spaces["cmd"]
        validate_native_seedvr2_argv(argv)
        spec = argv[argv.index("--upscaler") + 1]
        self.assertEqual(spec, str(self.ckpt_3b_nested).replace("\\", "/") + ":x2")
        self.assertEqual(argv[argv.index("--vae") + 1], str(self.vae_spaces).replace("\\", "/"))
        self.assertEqual(argv.count("--upscaler"), 1)
        self.assertEqual(argv.count("--vae"), 1)
        self.assertFalse(FORBIDDEN_FLAGS & set(argv))

    def test_seedvr2_full_modifier_argv_effective_and_summary(self):
        cfg = dict(self.cfg, vram_budget_mode="custom", vram_budget_custom_gb=8)
        plan = self._plan(
            cfg=cfg, upscaler="seedvr2-3b", quant="int8", color_fix="wavelet", batch_size=5,
            overlap=0, tile=512, tile_overlap=64, noise=0.5, seed=42, crf=18, pix_fmt="yuv444p",
        )
        self.assertTrue(plan["ok"], plan["conflicts"])
        self.assertEqual(plan["conflicts"], [])
        argv = plan["cmd"]
        validate_native_seedvr2_argv(argv)
        self.assertEqual(argv.count("--upscaler"), 1)
        spec = argv[argv.index("--upscaler") + 1]
        self.assertEqual(
            spec,
            "seedvr2_3b_int8_convrot.safetensors:x2:color-fix=wavelet:batch=5:overlap=0:"
            "tile=512:tile-overlap=64:noise=0.5:seed=42",
        )
        self.assertEqual(argv[argv.index("--vae") + 1], "seedvr2_ema_vae_fp16.safetensors")
        self.assertEqual(argv[argv.index("--models") + 1], str(self.models_dir).replace("\\", "/"))
        self.assertEqual(argv[argv.index("--ffmpeg") + 1], self.ffmpeg)
        self.assertEqual(argv[argv.index("--ffprobe") + 1], self.ffprobe)
        self.assertEqual(argv[argv.index("--crf") + 1], "18")
        self.assertEqual(argv[argv.index("--pix-fmt") + 1], "yuv444p")
        self.assertNotIn("--seed", argv)
        self.assertEqual([t for t in spec.split(":") if t.startswith("seed=")], ["seed=42"])
        self.assertEqual(argv[argv.index("--vram-budget") + 1], "8gb")
        self.assertEqual(argv[argv.index("-o") + 1], str(self.out_path))
        for forbidden in ("--preview", "--preview-dir", "--prompt", "--checkpoint", "--gpu-limit", "--spill-dir"):
            self.assertNotIn(forbidden, argv)
        eff = plan["effective"]
        self.assertEqual(eff["upscaler_family"], "seedvr2")
        self.assertEqual(eff["spec"], spec)
        self.assertEqual(eff["upscaler"], spec)
        self.assertEqual(eff["scale"], 2.0)
        self.assertEqual(eff["quant"], "int8")
        self.assertEqual(eff["color_fix"], "wavelet")
        self.assertEqual(eff["batch_size"], 5)
        self.assertEqual(eff["overlap"], 0)
        self.assertEqual(eff["tile"], 512)
        self.assertEqual(eff["tile_overlap"], 64)
        self.assertEqual(eff["noise"], 0.5)
        self.assertEqual(eff["vae"], "seedvr2_ema_vae_fp16.safetensors")
        self.assertEqual(eff["seed"], 42)
        self.assertIs(eff["device_validated"], False)
        self.assertEqual(eff["crf"], 18)
        self.assertEqual(eff["pix_fmt"], "yuv444p")
        self.assertEqual(eff["vram_budget"], "8gb")
        summary = plan["vram_plan"]["summary"]
        self.assertIn("SeedVR2 3B ×2", summary)
        self.assertIn("未实机验证", summary)

    def test_seedvr2_bf16_and_upscaler_string_modifiers(self):
        scan = self._scan(seed3=False, seed3_bf16=True)
        plan = self._plan(scan=scan, upscaler="seedvr2-3b", quant="bf16")
        self.assertTrue(plan["ok"], plan["conflicts"])
        spec = plan["cmd"][plan["cmd"].index("--upscaler") + 1]
        self.assertEqual(spec, "seedvr2_3b_bf16.safetensors:x2:quant=bf16")
        self.assertEqual(plan["effective"]["quant"], "bf16")

        plan_mods = self._plan(
            scan=scan,
            upscaler="seedvr2-3b:x2:quant=bf16:color-fix=adain:batch=9:overlap=4:"
                     "tile=256:tile-overlap=32:noise=0:seed=7",
            quant="int8", color_fix="lab", batch_size=0, overlap=2, tile=0, tile_overlap=64,
            noise=1.0, seed=-1,
        )
        self.assertTrue(plan_mods["ok"], plan_mods["conflicts"])
        validate_native_seedvr2_argv(plan_mods["cmd"])
        spec_mods = plan_mods["cmd"][plan_mods["cmd"].index("--upscaler") + 1]
        self.assertEqual(
            spec_mods,
            "seedvr2_3b_bf16.safetensors:x2:quant=bf16:color-fix=adain:batch=9:overlap=4:"
            "tile=256:tile-overlap=32:noise=0:seed=7",
        )
        self.assertNotIn("--seed", plan_mods["cmd"])
        self.assertEqual(
            [t for t in spec_mods.split(":") if t.startswith("seed=")], ["seed=7"]
        )
        self.assertEqual(spec_mods.count("seed=7"), 1)
        eff = plan_mods["effective"]
        self.assertEqual(eff["quant"], "bf16")
        self.assertEqual(eff["color_fix"], "adain")
        self.assertEqual(eff["batch_size"], 9)
        self.assertEqual(eff["overlap"], 4)
        self.assertEqual(eff["tile"], 256)
        self.assertEqual(eff["tile_overlap"], 32)
        self.assertEqual(eff["noise"], 0.0)
        self.assertEqual(eff["seed"], 7)

        # Explicit VAE override with spaces stays one token.
        scan_vae = self._scan(seed_vae=True, vae_in_spaces=True)
        plan_vae = self._plan(
            scan=scan_vae,
            upscaler=f"seedvr2-3b:x2:vae={str(self.vae_spaces)}",
        )
        self.assertTrue(plan_vae["ok"], plan_vae["conflicts"])
        validate_native_seedvr2_argv(plan_vae["cmd"])
        self.assertEqual(plan_vae["cmd"].count("--vae"), 1)
        spec_vae = plan_vae["cmd"][plan_vae["cmd"].index("--upscaler") + 1]
        self.assertNotIn("vae=", spec_vae)
        self.assertEqual(plan_vae["cmd"][plan_vae["cmd"].index("--vae") + 1],
                         str(self.vae_spaces).replace("\\", "/"))
        self.assertEqual(plan_vae["effective"]["vae"], str(self.vae_spaces).replace("\\", "/"))

    def test_seedvr2_rejections_are_readable_and_never_emit_commands(self):
        old_doc = copy.deepcopy(self.doc)
        old_doc["capabilities"]["video_upscale"] = copy.deepcopy(VU)
        cases = [
            ("old_engine", dict(doc=old_doc), "rocm_video_upscale_engine"),
            ("7b_alias", dict(scan=self._scan(seed3=True, seed7=True), upscaler="seedvr2-7b"),
             "rocm_video_upscale_engine"),
            ("7b_filename", dict(scan=self._scan(seed3=True, seed7=True),
                                 upscaler="seedvr2_7b_sharp_fp16.safetensors"),
             "rocm_video_upscale_engine"),
            ("missing_ckpt", dict(scan=self._scan(seed3=False)), "upscaler_ckpt_missing"),
            ("missing_vae", dict(scan=self._scan(seed_vae=False)), "upscaler_vae_missing"),
            ("missing_explicit_vae", dict(upscaler="seedvr2-3b:vae=missing_ema_vae.safetensors"),
             "upscaler_vae_missing"),
            ("image_input", dict(input_path=str(self.image)), "rocm_video_upscale_input"),
            ("scale_1", dict(scale=1), "rocm_video_upscale_scale"),
            ("scale_4", dict(scale=4), "rocm_video_upscale_scale"),
            ("scale_mod_x4", dict(upscaler="seedvr2-3b:x4"), "rocm_video_upscale_scale"),
            ("prequant_int8_bf16", dict(quant="bf16"), "upscaler_prequant_no_bf16"),
            ("invalid_quant", dict(quant="fp16"), "rocm_video_upscale_quant"),
            ("invalid_color_fix", dict(color_fix="sepia"), "rocm_video_upscale_color_fix"),
            ("invalid_batch", dict(batch_size=8), "rocm_video_upscale_batch"),
            ("invalid_batch_negative", dict(batch_size=-1), "rocm_video_upscale_batch"),
            ("invalid_overlap", dict(overlap=-1), "rocm_video_upscale_overlap"),
            ("invalid_tile", dict(tile=100), "rocm_video_upscale_tile"),
            ("invalid_tile_overlap", dict(tile_overlap=60), "rocm_video_upscale_tile_overlap"),
            ("invalid_noise", dict(noise=2.5), "rocm_video_upscale_noise"),
            ("invalid_seed", dict(seed=-2), "rocm_video_upscale_seed"),
            ("invalid_seed_mod", dict(upscaler="seedvr2-3b:seed=-1"), "rocm_video_upscale_seed"),
            ("relay_detail", dict(detail=0.5), "rocm_video_upscale_unsupported_field"),
            ("relay_interval", dict(interval=10), "rocm_video_upscale_unsupported_field"),
            ("detail_mod", dict(upscaler="seedvr2-3b:detail=0.5"), "rocm_video_upscale_unsupported_field"),
            ("unknown_modifier", dict(upscaler="seedvr2-3b:foo=bar"), "rocm_video_upscale_modifier"),
            ("duplicate_modifier", dict(upscaler="seedvr2-3b:x2:x2"), "rocm_video_upscale_scale"),
            ("extra_args_preview", dict(extra_args="--preview on"), "rocm_video_upscale_extra"),
            ("extra_args_prompt", dict(extra_args="--prompt hello"), "rocm_video_upscale_extra"),
            ("extra_args_checkpoint", dict(extra_args="--checkpoint other.safetensors"),
             "rocm_video_upscale_extra"),
            ("extra_args_spill", dict(extra_args="--spill-dir /tmp/x"), "rocm_video_upscale_extra"),
            ("bad_crf", dict(crf=52), "rocm_video_upscale_format"),
            ("bad_pix_fmt", dict(pix_fmt="yuv422p"), "rocm_video_upscale_format"),
            ("gpu_limit", dict(gpu_limit=75), "rocm_video_upscale_gpu_limit"),
            ("bad_output_ext", dict(out_path=self.root / "out.avi"), "rocm_video_upscale_output"),
            ("same_output", dict(out_path=self.video), "rocm_video_upscale_output"),
        ]
        for name, kwargs, cid in cases:
            with self.subTest(name=name, cid=cid):
                plan = self._plan(**kwargs)
                self._assert_blocked(plan, cid)
        seven = self._plan(scan=self._scan(seed3=True, seed7=True), upscaler="seedvr2-7b")
        msg7 = next(c["message"] for c in seven["conflicts"] if c["id"] == "rocm_video_upscale_engine")
        self.assertIn("7B", msg7)
        self.assertTrue(next(c for c in seven["conflicts"] if c["id"] == "rocm_video_upscale_engine")["fix_label"])
        missing = self._plan(scan=self._scan(seed3=False))
        hit_missing = next(c for c in missing["conflicts"] if c["id"] == "upscaler_ckpt_missing")
        self.assertTrue(hit_missing["fix_label"])
        self.assertTrue(hit_missing["fix_patch"])
        no_ff = None
        with patch.object(studio, "scan_models_directory", return_value=self._scan()), \
             patch.object(studio, "find_tool", return_value=""), \
             patch.object(studio, "TELA_EXE", self.tela):
            no_ff = studio.compile_upscale_plan(
                studio.UpscaleReq(input_path=str(self.video), upscaler="seedvr2-3b"),
                self.cfg, self.doc, out_path_str=str(self.out_path),
            )
        self.assertTrue({"rocm_video_upscale_ffmpeg", "rocm_video_upscale_ffprobe"} <= self._conflict_ids(no_ff))
        self.assertEqual(no_ff["cmd"], [])

    def test_seedvr2_status_readiness_and_relay_regression(self):
        scan = self._scan(seed3=True, seed_vae=True, relay=False, relay_vae=False)
        rp._rocm_image_status(scan, self.doc["capabilities"])
        self.assertTrue(scan["rocm_seedvr2_supported"])
        self.assertTrue(scan["rocm_seedvr2_ready"])
        self.assertEqual(scan["rocm_seedvr2_models"], ["seedvr2-3b"])
        self.assertEqual(scan["rocm_seedvr2_scales"], [2])
        self.assertEqual(scan["rocm_seedvr2_quant"], ["auto", "int8", "bf16"])
        self.assertEqual(scan["rocm_seedvr2_color_fix"], ["lab", "wavelet", "adain", "off"])
        self.assertEqual(scan["rocm_seedvr2_weights"], ["int8_convrot", "bf16"])
        self.assertIs(scan["rocm_seedvr2_device_validated"], False)
        self.assertEqual(scan["rocm_seedvr2_missing"], [])
        self.assertTrue(scan["ready_for_seedvr2_3b"])
        self.assertFalse(scan["ready_for_seedvr2_7b"])
        self.assertTrue(scan["ready_for_upscale"])
        self.assertEqual(scan["rocm_upscale_ready_scales"], [])

        no_ckpt = self._scan(seed3=False, relay=False, relay_vae=False)
        rp._rocm_image_status(no_ckpt, self.doc["capabilities"])
        self.assertFalse(no_ckpt["rocm_seedvr2_ready"])
        self.assertFalse(no_ckpt["ready_for_seedvr2_3b"])
        self.assertIn("checkpoint:seedvr2-3b", no_ckpt["rocm_seedvr2_missing"])

        no_vae = self._scan(seed_vae=False, relay=False, relay_vae=False)
        rp._rocm_image_status(no_vae, self.doc["capabilities"])
        self.assertFalse(no_vae["rocm_seedvr2_ready"])
        self.assertIn("vae:seedvr2_ema_vae", no_vae["rocm_seedvr2_missing"])

        seven_only = self._scan(seed3=False, seed7=True, relay=False, relay_vae=False)
        rp._rocm_image_status(seven_only, self.doc["capabilities"])
        self.assertFalse(seven_only["ready_for_seedvr2_3b"])
        self.assertFalse(seven_only["ready_for_seedvr2_7b"])

        old_caps = copy.deepcopy(self.doc["capabilities"])
        old_caps["video_upscale"] = copy.deepcopy(VU)
        old_scan = self._scan(seed3=True)
        rp._rocm_image_status(old_scan, old_caps)
        self.assertFalse(old_scan["rocm_seedvr2_supported"])
        self.assertFalse(old_scan["ready_for_seedvr2_3b"])
        self.assertIn("capabilities.seedvr2", old_scan["rocm_seedvr2_missing"])

        # RelayVSR regression on an engine declaring both routes.
        relay_scan = self._scan(relay=True, relay_vae=True)
        relay_plan = self._plan(scan=relay_scan, upscaler="relayvsr", scale=2, quant="int8",
                                detail=0.75, interval=10, seed=42)
        self.assertTrue(relay_plan["ok"], relay_plan["conflicts"])
        spec = relay_plan["cmd"][relay_plan["cmd"].index("--upscaler") + 1]
        self.assertTrue(spec.startswith("relayvsr_x2_lightx2v_int8_convrot.safetensors:x2:"), spec)
        self.assertIn("detail=0.75", spec)
        self.assertIn("interval=10", spec)
        self.assertEqual(relay_plan["effective"]["upscaler_family"], "relayvsr")

        # A SeedVR2-only engine still rejects RelayVSR requests with a readable conflict.
        seed_only_doc = copy.deepcopy(self.doc)
        seed_only_doc["capabilities"]["video_upscale"]["models"] = ["seedvr2-3b"]
        seed_only_plan = self._plan(scan=self._scan(), doc=seed_only_doc, upscaler="relayvsr")
        self._assert_blocked(seed_only_plan, "rocm_video_upscale_engine")

    def test_seedvr2_seed_single_carrier_and_modifier_precedence(self):
        # The native validator itself must reject dual carriers.
        base_argv = [
            "tela", "render", "--device", "0", "-i", str(self.video),
            "--upscaler", "seedvr2_3b_int8_convrot.safetensors:x2:seed=7",
            "--models", str(self.models_dir), "--vae", "seedvr2_ema_vae_fp16.safetensors",
            "--ffmpeg", self.ffmpeg, "--ffprobe", self.ffprobe, "-o", str(self.out_path),
        ]
        validate_native_seedvr2_argv(base_argv)
        with self.assertRaises(AssertionError):
            validate_native_seedvr2_argv(base_argv[:-2] + ["--seed", "7", "-o", str(self.out_path)])
        with self.assertRaises(AssertionError):
            validate_native_seedvr2_argv(
                base_argv[:7] + ["seedvr2_3b_int8_convrot.safetensors:x2:vae=seedvr2_ema_vae_fp16.safetensors"]
                + base_argv[8:]
            )

        # Default -1 (random): neither `--seed` nor `:seed=` is emitted.
        default_plan = self._plan()
        self.assertTrue(default_plan["ok"], default_plan["conflicts"])
        argv = default_plan["cmd"]
        validate_native_seedvr2_argv(argv)
        spec = argv[argv.index("--upscaler") + 1]
        self.assertEqual(spec, "seedvr2_3b_int8_convrot.safetensors:x2")
        self.assertNotIn("--seed", argv)
        self.assertEqual([t for t in spec.split(":") if t.startswith("seed=")], [])
        self.assertEqual(default_plan["effective"]["seed"], -1)

        # Explicit non-negative seed: exactly one carrier, inside the `--upscaler` spec.
        for seed in (0, 12345, (1 << 64) - 1):
            with self.subTest(seed=seed):
                plan = self._plan(seed=seed)
                self.assertTrue(plan["ok"], plan["conflicts"])
                argv = plan["cmd"]
                validate_native_seedvr2_argv(argv)
                spec = argv[argv.index("--upscaler") + 1]
                self.assertEqual(spec, f"seedvr2_3b_int8_convrot.safetensors:x2:seed={seed}")
                self.assertEqual([t for t in spec.split(":") if t.startswith("seed=")],
                                 [f"seed={seed}"])
                self.assertNotIn("--seed", argv)
                self.assertEqual(plan["effective"]["seed"], seed)

        # `:seed=` modifier overrides req.seed and still uses a single carrier.
        mod_plan = self._plan(upscaler="seedvr2-3b:seed=7", seed=12345)
        self.assertTrue(mod_plan["ok"], mod_plan["conflicts"])
        argv = mod_plan["cmd"]
        validate_native_seedvr2_argv(argv)
        spec = argv[argv.index("--upscaler") + 1]
        self.assertEqual(spec, "seedvr2_3b_int8_convrot.safetensors:x2:seed=7")
        self.assertNotIn("--seed", argv)
        self.assertEqual(mod_plan["effective"]["seed"], 7)

        # Worker path: `_prepare_worker_seed` resolves random -1 to a non-negative seed,
        # and the compiled argv carries it only in the spec.
        with patch.object(studio, "_resolve_runtime_seed", return_value=12345):
            req = studio.UpscaleReq(
                input_path=str(self.video), upscaler="seedvr2-3b", scale=2.0, quant="int8",
                seed=-1, out_name="worker seed.mp4",
            )
            run_req, actual_seed, orig_seed = gr._prepare_worker_seed(req, None)
            self.assertEqual(actual_seed, 12345)
            self.assertEqual(orig_seed, -1)
            self.assertEqual(run_req.seed, 12345)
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
                input_path=str(self.video), upscaler="seedvr2-3b", scale=2.0, quant="int8",
                seed=-1, out_name="worker seed.mp4",
            )
            with patch.object(studio, "OUTPUT_DIR", out_root), \
                 patch.object(studio, "_safe_tela_io_dir", return_value=out_root), \
                 patch.object(studio, "_refresh_doc_if_queued_stale", return_value=self.doc), \
                 patch.object(studio, "TELA_EXE", self.tela), \
                 patch.object(studio, "scan_models_directory", return_value=scan), \
                 patch.object(studio, "find_tool", side_effect=lambda name: self.ffmpeg if name == "ffmpeg" else self.ffprobe), \
                 patch.object(studio, "probe_media_file", return_value={"probed": True, "width": 1280, "height": 720}), \
                 patch.object(studio, "_resolve_runtime_seed", return_value=12345), \
                 patch.object(studio.TASKS, "run_cmd", side_effect=fake_run), \
                 patch.object(studio.TASKS, "log"), \
                 patch.object(studio, "_record_last_run"):
                result = studio._worker_gen_upscale(req, self.cfg, self.doc)
        self.assertEqual(len(captured), 1)
        argv = captured[0]["cmd"]
        validate_native_seedvr2_argv(argv)
        spec = argv[argv.index("--upscaler") + 1]
        self.assertEqual(spec, "seedvr2_3b_int8_convrot.safetensors:x2:seed=12345")
        self.assertEqual([t for t in spec.split(":") if t.startswith("seed=")], ["seed=12345"])
        self.assertNotIn("--seed", argv)
        self.assertEqual(result["seed"], 12345)

    def test_seedvr2_preview_worker_argv_and_mocked_plan(self):
        scan = self._scan()
        with patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "find_tool", side_effect=lambda name: self.ffmpeg if name == "ffmpeg" else self.ffprobe), \
             patch.object(studio, "scan_models_directory", return_value=scan):
            plan = studio._preview_render_plan(
                studio.PreviewCmdReq(task="upscale", params={
                    "input_path": str(self.video), "upscaler": "seedvr2-3b", "scale": 2,
                    "quant": "int8", "color_fix": "adain", "batch_size": 5, "overlap": 4,
                    "tile": 256, "tile_overlap": 32, "noise": 0.75, "seed": 42,
                    "crf": 18, "pix_fmt": "yuv444p",
                }), self.cfg, self.doc,
            )
            with self.assertRaises(studio.HTTPException):
                studio._enqueue_render_batch(
                    "upscale",
                    studio.UpscaleReq(input_path=str(self.video), upscaler="seedvr2-7b"),
                    self.cfg, self.doc, source="mcp",
                )
        self.assertTrue(plan["readiness"]["ready"], plan["readiness"])
        self.assertFalse(plan["has_errors"], plan["conflicts"])
        display_argv = shlex.split(plan["cmd_display"])
        validate_native_seedvr2_argv(display_argv)
        self.assertEqual(plan["effective"]["upscaler_family"], "seedvr2")
        self.assertEqual(plan["effective"]["device_validated"], False)
        self.assertIn("--upscaler", plan["cmd_display"])
        self.assertIn("--vae", plan["cmd_display"])
        self.assertIn("--models", plan["cmd_display"])
        for forbidden in ("--preview", "--spill-dir", "--gpu-limit", "--prompt", "--checkpoint"):
            self.assertNotIn(forbidden, plan["cmd_display"])
        self.assertNotIn("cmd", plan)

        captured = []

        def fake_run(cmd, **kwargs):
            captured.append({"cmd": list(cmd), "kwargs": kwargs})
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"upscaled mp4")
            return 0

        with tempfile.TemporaryDirectory() as root:
            out_root = Path(root)
            (out_root / "upscales").mkdir()
            req = studio.UpscaleReq(
                input_path=str(self.video), upscaler="seedvr2-3b", scale=2.0, quant="int8",
                color_fix="wavelet", batch_size=5, overlap=0, tile=512, tile_overlap=64,
                noise=0.5, crf=18, pix_fmt="yuv444p", seed=42,
                out_name="seed out with space.mp4",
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
                self.assertTrue(Path(result["path"]).is_file())
        self.assertEqual(len(captured), 1)
        argv = captured[0]["cmd"]
        validate_native_seedvr2_argv(argv)
        self.assertEqual(argv.count("--upscaler"), 1)
        self.assertEqual(
            argv[argv.index("--upscaler") + 1],
            "seedvr2_3b_int8_convrot.safetensors:x2:color-fix=wavelet:batch=5:overlap=0:"
            "tile=512:tile-overlap=64:noise=0.5:seed=42",
        )
        self.assertEqual(argv[argv.index("--vae") + 1], "seedvr2_ema_vae_fp16.safetensors")
        self.assertEqual(argv[argv.index("-i") + 1], str(self.video))
        self.assertEqual(argv[argv.index("--models") + 1], str(self.models_dir).replace("\\", "/"))
        self.assertNotIn("--seed", argv)
        self.assertEqual(argv[argv.index("--vae") + 1], "seedvr2_ema_vae_fp16.safetensors")
        self.assertNotIn("vae=", argv[argv.index("--upscaler") + 1])
        self.assertEqual(meta["kind"], "upscale")
        self.assertEqual(meta["upscaler_family"], "seedvr2")
        self.assertEqual(meta["params"]["color_fix"], "wavelet")
        self.assertEqual(meta["params"]["batch_size"], 5)
        self.assertEqual(meta["params"]["seed"], 42)


if __name__ == "__main__":
    unittest.main()
