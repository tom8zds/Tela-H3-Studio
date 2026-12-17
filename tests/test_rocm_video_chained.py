"""Offline tests for ROCm chained video generation + pixel upscaling (standard FL2VA/Ref2VA)."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import app as studio
from studio.compilers import rocm_pipelines as rp


def chained_vu():
    return {
        "available": True, "target": "video",
        "models": ["relayvsr", "seedvr2"], "aliases": ["relayvsr", "relayvsr-x2", "relayvsr-x4"],
        "scales": [2, 4], "weights": ["int8_convrot", "bf16"], "quant": ["auto", "int8", "bf16"],
        "standalone": True, "chained": True,
        "chained_models": ["relayvsr", "seedvr2-3b"],
        "chained_upscalers": {"relayvsr": [2, 4], "seedvr2-3b": [2]},
        "chained_routes": ["text_to_video", "fl2va", "ref2va"],
        "chained_audio": "preserve_generated",
        "chained_intermediate_lossy": False,
        "chained_device_validated": False,
        "seedvr2_chained": True,
        "chained_generation_only_video": True,
        "image": False, "seedvr2": True,
        "seedvr2_models": ["seedvr2-3b"], "seedvr2_scales": [2],
        "seedvr2_weights": ["int8_convrot", "bf16"],
        "seedvr2_quant": ["auto", "int8", "bf16"],
        "seedvr2_color_fix": ["lab", "wavelet", "adain", "off"],
        "seedvr2_7b": False, "seedvr2_device_validated": False,
        "pix_fmt": ["yuv420p", "yuv444p"], "vram_budget": True, "device_validated": False,
    }


ALLOWED_VIDEO_FLAGS = {
    "--models", "--checkpoint", "--text-encoder", "--video-vae", "--audio-vae", "--tokenizer",
    "--prompt", "--prompt-neg", "--size", "--frames", "--audio", "--sampler", "--steps",
    "--knots", "--shift", "--cfg", "--seed", "--crf", "--pix-fmt", "--ffmpeg", "--ffprobe",
    "--quant", "--lora", "--video-preset", "--step-cache", "--step-cache-thresh",
    "--step-cache-alpha", "--preview", "--vram-budget", "--ram-budget", "--device",
    "--upscaler", "--latent-upscaler", "--first-frame", "--last-frame", "--ref", "-o",
}
SINGLE_FLAGS = {
    "--models", "--checkpoint", "--text-encoder", "--video-vae", "--audio-vae", "--tokenizer",
    "--prompt", "--prompt-neg", "--size", "--frames", "--audio", "--sampler", "--steps",
    "--knots", "--shift", "--cfg", "--seed", "--crf", "--pix-fmt", "--ffmpeg", "--ffprobe",
    "--preview", "--vram-budget", "--ram-budget", "--device", "--upscaler",
    "--latent-upscaler", "-o",
}
FORBIDDEN_CHAINED_FLAGS = {
    "--vae", "--extend", "--dub", "--canvas", "--mask", "--input", "-i", "--shots",
    "--remake", "--spatial-upscaler",
}
RELAY_MODS = {"detail", "interval", "quant", "vae", "seed"}
SEEDVR2_MODS = {"quant", "vae", "color-fix", "batch", "overlap", "tile", "tile-overlap", "noise", "seed"}


def validate_chained_argv(argv):
    assert argv and argv[0]
    assert argv[1] == "render", argv[:2]
    seen = set()
    spec_val = None
    i = 2
    while i < len(argv):
        key = argv[i]
        assert key.startswith("-"), f"unexpected positional argv token: {key!r}"
        assert key in ALLOWED_VIDEO_FLAGS, f"unsupported native option: {key}"
        assert i + 1 < len(argv), f"missing value for {key}"
        val = argv[i + 1]
        assert not val.startswith("--"), f"missing value for {key}: {val!r}"
        if key in SINGLE_FLAGS:
            assert key not in seen, f"duplicate {key}"
            seen.add(key)
        if key == "--upscaler":
            spec_val = val
        if key == "--seed":
            assert int(val) >= 0 or val == "-1"
        i += 2
    assert spec_val is not None, "--upscaler missing"
    assert not (FORBIDDEN_CHAINED_FLAGS & set(argv)), FORBIDDEN_CHAINED_FLAGS & set(argv)
    assert "--latent-upscaler" not in seen
    assert {"--ffmpeg", "--ffprobe", "-o", "--upscaler", "--seed", "--checkpoint", "--prompt"} <= seen
    out = argv[argv.index("-o") + 1]
    assert out.lower().endswith(".mp4"), out
    tokens = spec_val.split(":")
    base, mods = tokens[0], tokens[1:]
    assert base, spec_val
    is_seed = "seedvr2" in spec_val.lower()
    mod_keys = set()
    scale_tokens = 0
    for tok in mods:
        if tok in ("x2", "x4"):
            scale_tokens += 1
            assert scale_tokens == 1, f"duplicate scale token: {spec_val}"
            if is_seed:
                assert tok == "x2", spec_val
            continue
        assert "=" in tok, f"unknown modifier {tok!r}"
        mk, mv = tok.split("=", 1)
        assert mk in (SEEDVR2_MODS if is_seed else RELAY_MODS), (is_seed, mk)
        assert mk not in mod_keys, f"duplicate modifier {mk}"
        mod_keys.add(mk)
        if mk == "quant":
            assert mv in {"auto", "int8", "bf16"}
        elif mk == "detail":
            assert 0.0 <= float(mv) <= 1.0
        elif mk == "interval":
            assert int(mv) >= 1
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
    assert "vae" in mod_keys, f"chained spec must carry :vae=: {spec_val}"
    return spec_val


class RocmVideoChainedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rocm chained unit-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models_dir = self.root / "models with space"
        self.tok_dir = self.models_dir / "text_encoders" / "qwen25_tokenizer"
        self.tok_dir.mkdir(parents=True)
        (self.tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
        (self.tok_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        self.cfg = {
            "models_dir": str(self.models_dir),
            "text_quant": "auto",
            "comfyui_fallback": False,
        }
        self.doc = {
            "backend": "rocm", "hip_device_ok": True, "gpu_count": 1, "gpu_device": 0,
            "gpu_arch": "gfx1100", "vram_total_gb": 16, "tela_version": "0.5.3-rocm",
            "tela_caps": {"rocm_ck_sol_tiled": True},
            "capabilities": {
                "video": True, "text_to_video": True, "video_audio": True,
                "image_to_video": True, "video_keyframes": True,
                "reference_to_video": True, "video_reference_files": True,
                "video_attention": ["bf16", "bf16-wmma", "ck-int8-tiled", "ck-sol-tiled"],
                "video_step_cache": ["off", "tea", "taylor"],
                "video_czx15": True, "video_czx15_fast": True,
                "video_lightx2v_fl2va_8step": True, "video_lightx_fast": True,
                "video_pika_ref2va_6step": True, "video_pika_fast": True,
                "video_inpaint": True, "video_inpaint_device_validated": False,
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
                "video_upscale": chained_vu(),
            },
        }
        # Upstream weight/VAE files with spaces in path.
        self.ck_x2 = self.models_dir / "diffusion_models" / "relayvsr_x2_lightx2v_int8_convrot.safetensors"
        self.ck_x2_bf16 = self.models_dir / "diffusion_models" / "relayvsr_x2_lightx2v_bf16.safetensors"
        self.ck_x4 = self.models_dir / "diffusion_models" / "relayvsr_x4_lightx2v_bf16.safetensors"
        self.vae_x2 = self.models_dir / "vae" / "relayvsr_flash_vae_x2_fp32.safetensors"
        self.vae_x4 = self.models_dir / "vae" / "relayvsr_flash_vae_x4_fp32.safetensors"
        self.seed_3b = self.models_dir / "diffusion_models" / "seedvr2_3b_int8_convrot.safetensors"
        self.seed_3b_bf16 = self.root / "嵌套 路径" / "seedvr2_3b_bf16.safetensors"
        self.seed_vae = self.models_dir / "vae" / "seedvr2_ema_vae_fp16.safetensors"
        self.seed_7b = self.models_dir / "diffusion_models" / "seedvr2_7b_sharp_fp16.safetensors"
        self.explicit_relay = self.root / "路径 含空格" / "explicit relay x2 weight.safetensors"
        self.explicit_seed = self.root / "路径 含空格" / "explicit seedvr2 3b weight.safetensors"
        self.explicit_vae = self.root / "VAE 目录" / "explicit upscale vae.safetensors"
        self.three_d_path = self.models_dir / "latent_upscale_models" / "3d conv upscaler v1.safetensors"
        for fp in (self.ck_x2, self.ck_x2_bf16, self.ck_x4, self.vae_x2, self.vae_x4,
                   self.seed_3b, self.seed_3b_bf16, self.seed_vae, self.seed_7b,
                   self.explicit_relay, self.explicit_seed, self.explicit_vae, self.three_d_path):
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(b"fake weight")
        self.scan = self._make_scan()
        self.probe_output = {
            "probed": True, "width": 512, "height": 512, "fps": 24.0,
            "duration": 1.0, "nb_frames": 24, "has_audio": True,
        }

    def _make_scan(self, *, relay_x2=True, relay_x4=True, seed3b=True, seed_vae=True,
                   relay_vae=True, seed7=False):
        upscalers = []
        if relay_x2:
            upscalers.append({
                "filename": self.ck_x2.name, "abs_path": str(self.ck_x2), "family": "relayvsr",
                "variant": "x2", "scale_factor": 2, "precision": "int8",
                "supports_bf16_optout": False, "compatible": True, "from_fallback": False,
                "folder": "diffusion_models",
            })
            upscalers.append({
                "filename": self.ck_x2_bf16.name, "abs_path": str(self.ck_x2_bf16), "family": "relayvsr",
                "variant": "x2", "scale_factor": 2, "precision": "bf16",
                "supports_bf16_optout": True, "compatible": True, "from_fallback": False,
                "folder": "diffusion_models",
            })
        if relay_x4:
            upscalers.append({
                "filename": self.ck_x4.name, "abs_path": str(self.ck_x4), "family": "relayvsr",
                "variant": "x4", "scale_factor": 4, "precision": "bf16",
                "supports_bf16_optout": True, "compatible": True, "from_fallback": False,
                "folder": "diffusion_models",
            })
        if seed3b:
            upscalers.append({
                "filename": self.seed_3b.name, "abs_path": str(self.seed_3b), "family": "seedvr2",
                "variant": "3b", "scale_factor": 2, "precision": "int8",
                "supports_bf16_optout": False, "compatible": True, "from_fallback": False,
                "folder": "diffusion_models",
            })
            upscalers.append({
                "filename": "嵌套 路径/seedvr2_3b_bf16.safetensors",
                "abs_path": str(self.seed_3b_bf16), "family": "seedvr2",
                "variant": "3b", "scale_factor": 2, "precision": "bf16",
                "supports_bf16_optout": True, "compatible": True, "from_fallback": True,
                "folder": "diffusion_models",
            })
        if seed7:
            upscalers.append({
                "filename": self.seed_7b.name, "abs_path": str(self.seed_7b), "family": "seedvr2",
                "variant": "7b", "scale_factor": 2, "precision": "fp16",
                "supports_bf16_optout": True, "compatible": True, "from_fallback": False,
                "folder": "diffusion_models",
            })
        vaes = []
        if relay_vae:
            vaes.extend([
                {
                    "filename": self.vae_x2.name, "abs_path": str(self.vae_x2),
                    "family": "relayvsr", "upscale_factor": 2, "from_fallback": False,
                },
                {
                    "filename": self.vae_x4.name, "abs_path": str(self.vae_x4),
                    "family": "relayvsr", "upscale_factor": 4, "from_fallback": False,
                },
            ])
        if seed_vae:
            vaes.append({
                "filename": self.seed_vae.name, "abs_path": str(self.seed_vae),
                "family": "seedvr2", "upscale_factor": 2, "from_fallback": False,
            })
        return {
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
                 "abs_path": str(self.three_d_path), "size_gb": 0.6,
                 "variant": "3d_conv_v1", "precision": "BF16"},
            ],
            "available_upscalers": upscalers,
            "available_upscaler_vaes": vaes,
            "qwen_tokenizer_dir": str(self.tok_dir),
        }

    def plan(self, doc=None, scan=None, **kwargs):
        data = {
            "prompt": "一只猫", "aspect": "custom", "size": "256x256", "seconds": 1,
            "seed": 12345, "video_submode": "standard", "audio_mode": "generate",
            "steps": 25, "shift": "6/3", "cfg": 1.0, "lora": "none",
            "latent_upscaler": "off",
        }
        data.update(kwargs)
        with patch.object(studio, "scan_models_directory", return_value=scan or self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: f"/tools with space/{name}"):
            return studio.compile_video_plan(
                studio.VideoGenReq(**data), self.cfg, doc or self.doc, is_preview=True)

    def preview(self, doc=None, scan=None, **kwargs):
        params = {
            "prompt": "一只猫", "aspect": "custom", "size": "256x256", "seconds": 1,
            "seed": 12345, "video_submode": "standard", "audio_mode": "generate",
            "steps": 25, "shift": "6/3", "cfg": 1.0, "lora": "none",
            "latent_upscaler": "off",
        }
        params.update(kwargs)
        with patch.object(studio, "scan_models_directory", return_value=scan or self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: f"/tools with space/{name}"):
            return studio._preview_render_plan(
                studio.PreviewCmdReq(task="video", params=params), self.cfg, doc or self.doc)

    def assert_conflict(self, plan, cid, *, contains=None):
        self.assertFalse(plan["ok"])
        ids = [c["id"] for c in plan["conflicts"]]
        self.assertIn(cid, ids)
        if contains:
            text = " ".join(c["message"] for c in plan["conflicts"])
            self.assertIn(contains, text)
        self.assertEqual(plan["cmd"], [])
        self.assertTrue(plan["has_hard_errors"])

    def _doc_without_chained(self):
        doc = copy.deepcopy(self.doc)
        doc["capabilities"].pop("video_upscale", None)
        return doc

    def test_default_off_and_unrequested_argv_regression(self):
        base = self.plan()
        self.assertTrue(base["ok"], base["conflicts"])
        cmd = base["cmd"]
        self.assertNotIn("--upscaler", cmd)
        validate_off = list(cmd)
        for off in ("off", "none", ""):
            p = self.plan(upscaler=off)
            self.assertTrue(p["ok"], p["conflicts"])
            self.assertNotIn("--upscaler", p["cmd"])
            self.assertEqual(p["cmd"], validate_off)
            self.assertNotIn("chained", p["effective"])
            self.assertNotIn("串联超分", p["vram_plan"]["summary"])
        self.assertNotIn("--ffprobe", cmd)
        self.assertEqual(cmd[cmd.index("--seed") + 1], "12345")

    def test_chained_relayvsr_x2_x4_and_seedvr2_3b_argv(self):
        relay2 = self.plan(upscaler="relayvsr")
        self.assertTrue(relay2["ok"], relay2["conflicts"])
        spec = validate_chained_argv(relay2["cmd"])
        self.assertEqual(
            spec,
            "relayvsr_x2_lightx2v_int8_convrot.safetensors:x2:vae=relayvsr_flash_vae_x2_fp32.safetensors")
        cmd = relay2["cmd"]
        self.assertEqual([x for x in cmd if x == "--upscaler"].__len__(), 1)
        self.assertEqual([x for x in cmd if x == "--seed"].__len__(), 1)
        self.assertNotIn(":seed=", spec)
        self.assertNotIn("--latent-upscaler", cmd)
        self.assertEqual(cmd[cmd.index("--seed") + 1], "12345")
        self.assertTrue(cmd[cmd.index("-o") + 1].lower().endswith(".mp4"))
        eff = relay2["effective"]
        self.assertEqual(eff["upscaler_family"], "relayvsr")
        self.assertEqual(eff["upscaler"], spec)
        self.assertEqual(eff["model"], "relayvsr")
        self.assertTrue(eff["chained"])
        self.assertEqual(eff["scale"], 2.0)
        self.assertEqual(eff["upscaler_scale"], 2.0)
        self.assertEqual(eff["output_size"], "512x512")
        self.assertEqual(eff["base_size"], "256x256")
        self.assertFalse(eff["device_validated"])
        self.assertFalse(eff["chained_device_validated"])
        summary = relay2["vram_plan"]["summary"]
        self.assertIn("串联超分", summary)
        self.assertIn("RelayVSR ×2", summary)
        self.assertIn("未实机验证", summary)

        relay4 = self.plan(upscaler="relayvsr-x4", upscaler_scale=4)
        self.assertTrue(relay4["ok"], relay4["conflicts"])
        spec4 = validate_chained_argv(relay4["cmd"])
        self.assertEqual(
            spec4,
            "relayvsr_x4_lightx2v_bf16.safetensors:x4:vae=relayvsr_flash_vae_x4_fp32.safetensors")
        self.assertEqual(relay4["effective"]["scale"], 4.0)
        self.assertEqual(relay4["effective"]["output_size"], "1024x1024")
        self.assertIn("RelayVSR ×4", relay4["vram_plan"]["summary"])
        # x4 alias also works with the schema default scale field.
        relay4_default = self.plan(upscaler="relayvsr-x4")
        self.assertTrue(relay4_default["ok"], relay4_default["conflicts"])
        self.assertEqual(relay4_default["effective"]["scale"], 4.0)

        seed = self.plan(upscaler="seedvr2-3b")
        self.assertTrue(seed["ok"], seed["conflicts"])
        seed_spec = validate_chained_argv(seed["cmd"])
        self.assertEqual(
            seed_spec,
            "seedvr2_3b_int8_convrot.safetensors:x2:vae=seedvr2_ema_vae_fp16.safetensors")
        self.assertEqual(seed["cmd"].count("--upscaler"), 1)
        self.assertEqual(seed["cmd"].count("--seed"), 1)
        self.assertNotIn("--latent-upscaler", seed["cmd"])
        self.assertEqual(seed["effective"]["upscaler_family"], "seedvr2")
        self.assertEqual(seed["effective"]["model"], "seedvr2-3b")
        self.assertEqual(seed["effective"]["output_size"], "512x512")
        self.assertTrue(seed["effective"]["chained"])
        self.assertFalse(seed["effective"]["device_validated"])
        self.assertFalse(seed["effective"]["chained_device_validated"])
        self.assertIn("SeedVR2 3B ×2", seed["vram_plan"]["summary"])
        self.assertIn("未实机验证", seed["vram_plan"]["summary"])

        # Standard routes: FL2VA first/last frames and Ref2VA multi-reference.
        fl2va = self.plan(video_submode="fl2va", first_frame="start.png", last_frame="end.png",
                          upscaler="relayvsr")
        self.assertTrue(fl2va["ok"], fl2va["conflicts"])
        self.assertEqual(fl2va["effective"]["rocm_workflow"], "FL2VA")
        validate_chained_argv(fl2va["cmd"])
        ref2va = self.plan(video_submode="multiref", ref_items=["ref a.png:0.28mp"],
                           upscaler="seedvr2-3b")
        self.assertTrue(ref2va["ok"], ref2va["conflicts"])
        self.assertEqual(ref2va["effective"]["rocm_workflow"], "Ref2VA")
        validate_chained_argv(ref2va["cmd"])

    def test_modifiers_and_paths_with_spaces(self):
        relay_mod = self.plan(
            upscaler="relayvsr_x2_lightx2v_bf16.safetensors:detail=0.5:interval=7:quant=bf16:seed=99")
        self.assertTrue(relay_mod["ok"], relay_mod["conflicts"])
        spec = validate_chained_argv(relay_mod["cmd"])
        self.assertIn("relayvsr_x2_lightx2v_bf16.safetensors", spec)
        self.assertIn(":x2:", spec)
        self.assertIn(":quant=bf16", spec)
        self.assertIn(":detail=0.5", spec)
        self.assertIn(":interval=7", spec)
        self.assertIn(":vae=relayvsr_flash_vae_x2_fp32.safetensors", spec)
        self.assertIn(":seed=99", spec)
        self.assertEqual(relay_mod["effective"]["detail"], 0.5)
        self.assertEqual(relay_mod["effective"]["interval"], 7)
        self.assertEqual(relay_mod["effective"]["quant"], "bf16")
        self.assertEqual(relay_mod["cmd"].count("--seed"), 1)

        # Explicit weight/VAE paths containing spaces stay one argv token.
        relay_path = self.plan(
            upscaler=f"{self.explicit_relay}:detail=0.25:vae={self.explicit_vae}")
        self.assertTrue(relay_path["ok"], relay_path["conflicts"])
        rspec = validate_chained_argv(relay_path["cmd"])
        up_val = relay_path["cmd"][relay_path["cmd"].index("--upscaler") + 1]
        self.assertEqual(up_val, rspec)
        self.assertIn(str(self.explicit_relay).replace("\\", "/"), rspec)
        self.assertIn(str(self.explicit_vae).replace("\\", "/"), rspec)
        self.assertIn(" ", rspec)
        self.assertIn(":detail=0.25", rspec)
        self.assertNotIn("--vae", relay_path["cmd"])

        seed_mod = self.plan(
            upscaler="seedvr2-3b:color-fix=wavelet:tile=128:batch=5:overlap=3:noise=0.5:x2")
        self.assertTrue(seed_mod["ok"], seed_mod["conflicts"])
        sspec = validate_chained_argv(seed_mod["cmd"])
        for token in (":x2", ":color-fix=wavelet", ":tile=128", ":batch=5", ":overlap=3", ":noise=0.5"):
            self.assertIn(token, sspec)
        self.assertEqual(seed_mod["effective"]["color_fix"], "wavelet")
        self.assertEqual(seed_mod["effective"]["tile"], 128)
        self.assertEqual(seed_mod["effective"]["batch"], 5)

        seed_path = self.plan(
            upscaler=f"{self.explicit_seed}:color-fix=adain:vae={self.explicit_vae}")
        self.assertTrue(seed_path["ok"], seed_path["conflicts"])
        spath_spec = validate_chained_argv(seed_path["cmd"])
        self.assertIn(str(self.explicit_seed).replace("\\", "/"), spath_spec)
        self.assertIn(str(self.explicit_vae).replace("\\", "/"), spath_spec)
        self.assertIn(":color-fix=adain", spath_spec)
        self.assertIn(" ", spath_spec)
        self.assertNotIn("--vae", seed_path["cmd"])

        # Nested fallback weight path resolves to the absolute path token.
        nested = self.plan(upscaler="seedvr2_3b_bf16.safetensors")
        self.assertTrue(nested["ok"], nested["conflicts"])
        nested_spec = validate_chained_argv(nested["cmd"])
        self.assertIn(str(self.seed_3b_bf16).replace("\\", "/"), nested_spec)

    def test_rejects_old_engine_7b_missing_models_scales_and_prequant(self):
        old = self.plan(doc=self._doc_without_chained(), upscaler="relayvsr")
        self.assert_conflict(old, "rocm_video_post", contains="video_upscale")
        false_doc = copy.deepcopy(self.doc)
        false_doc["capabilities"]["video_upscale"]["chained"] = False
        self.assert_conflict(self.plan(doc=false_doc, upscaler="relayvsr"), "rocm_video_post")
        bad_doc = copy.deepcopy(self.doc)
        bad_doc["capabilities"]["video_upscale"].pop("chained_upscalers")
        self.assert_conflict(self.plan(doc=bad_doc, upscaler="relayvsr"), "rocm_video_post")

        seven = self.plan(upscaler="seedvr2-7b")
        self.assert_conflict(seven, "rocm_video_chained_model", contains="7B")
        seven_file = self.plan(upscaler=f"{self.seed_7b}")
        self.assert_conflict(seven_file, "rocm_video_chained_model", contains="7B")
        seven_scan = self.plan(scan=self._make_scan(seed7=True), upscaler="seedvr2_7b_sharp_fp16.safetensors")
        self.assert_conflict(seven_scan, "rocm_video_chained_model", contains="7B")

        no_seed = self.plan(scan=self._make_scan(seed3b=False), upscaler="seedvr2-3b")
        self.assert_conflict(no_seed, "upscaler_ckpt_missing", contains="SeedVR2 3B")
        no_seed_vae = self.plan(scan=self._make_scan(seed_vae=False), upscaler="seedvr2-3b")
        self.assert_conflict(no_seed_vae, "upscaler_vae_missing", contains="EMA VAE")
        no_relay = self.plan(scan=self._make_scan(relay_x2=False, relay_x4=False), upscaler="relayvsr")
        self.assert_conflict(no_relay, "upscaler_ckpt_missing", contains="RelayVSR")
        no_relay_vae = self.plan(scan=self._make_scan(relay_vae=False), upscaler="relayvsr")
        self.assert_conflict(no_relay_vae, "upscaler_vae_missing", contains="Flash VAE")
        bad_vae = self.plan(upscaler="seedvr2-3b:vae=missing vae path.safetensors")
        self.assert_conflict(bad_vae, "upscaler_vae_missing", contains="EMA VAE")

        seed_scale = self.plan(upscaler="seedvr2-3b", upscaler_scale=4)
        self.assert_conflict(seed_scale, "rocm_video_chained_scale", contains="2×")
        seed_mod_scale = self.plan(upscaler="seedvr2-3b:x4")
        self.assert_conflict(seed_mod_scale, "rocm_video_chained_scale", contains="2×")
        relay_bad_scale = self.plan(upscaler="relayvsr", upscaler_scale=3)
        self.assert_conflict(relay_bad_scale, "rocm_video_chained_scale")
        relay_x1 = self.plan(upscaler="relayvsr:x1")
        self.assert_conflict(relay_x1, "rocm_video_chained_scale")
        relay_alias_x1 = self.plan(upscaler="relayvsr-x1")
        self.assert_conflict(relay_alias_x1, "rocm_video_chained_scale")

        cap_no_seed = copy.deepcopy(self.doc)
        cap_no_seed["capabilities"]["video_upscale"]["chained_models"] = ["relayvsr"]
        cap_no_seed["capabilities"]["video_upscale"]["chained_upscalers"] = {"relayvsr": [2, 4]}
        self.assert_conflict(self.plan(doc=cap_no_seed, upscaler="seedvr2-3b"),
                             "rocm_video_chained_model")
        cap_no_x4 = copy.deepcopy(self.doc)
        cap_no_x4["capabilities"]["video_upscale"]["chained_upscalers"] = {
            "relayvsr": [2], "seedvr2-3b": [2]}
        self.assert_conflict(self.plan(doc=cap_no_x4, upscaler="relayvsr-x4", upscaler_scale=4),
                             "rocm_video_chained_scale")
        cap_routes = copy.deepcopy(self.doc)
        cap_routes["capabilities"]["video_upscale"]["chained_routes"] = ["fl2va", "ref2va"]
        self.assert_conflict(self.plan(doc=cap_routes, upscaler="relayvsr"),
                             "rocm_video_chained_route")

        relay_prequant = self.plan(upscaler="relayvsr", upscaler_quant="bf16")
        self.assert_conflict(relay_prequant, "upscaler_prequant_no_bf16")
        seed_prequant = self.plan(upscaler="seedvr2-3b", upscaler_quant="bf16")
        self.assert_conflict(seed_prequant, "upscaler_prequant_no_bf16")

        # Unsupported modifiers / values / cross-family fields.
        self.assert_conflict(self.plan(upscaler="relayvsr:foo=1"), "rocm_video_chained_modifier")
        self.assert_conflict(self.plan(upscaler="relayvsr:tile=128"), "rocm_video_upscale_unsupported_field")
        self.assert_conflict(self.plan(upscaler="seedvr2-3b:detail=0.5"), "rocm_video_upscale_unsupported_field")
        self.assert_conflict(self.plan(upscaler="relayvsr:detail=2"), "rocm_video_chained_detail")
        self.assert_conflict(self.plan(upscaler="relayvsr:interval=0"), "rocm_video_chained_interval")
        self.assert_conflict(self.plan(upscaler="relayvsr:quant=fp8"), "rocm_video_chained_quant")
        self.assert_conflict(self.plan(upscaler="seedvr2-3b:color-fix=bad"), "rocm_video_chained_color_fix")
        self.assert_conflict(self.plan(upscaler="seedvr2-3b:tile=100"), "rocm_video_chained_tile")
        self.assert_conflict(self.plan(upscaler="seedvr2-3b:batch=2"), "rocm_video_chained_batch")
        self.assert_conflict(self.plan(upscaler="seedvr2-3b:overlap=-1"), "rocm_video_chained_overlap")
        self.assert_conflict(self.plan(upscaler="seedvr2-3b:tile-overlap=9"), "rocm_video_chained_tile_overlap")
        self.assert_conflict(self.plan(upscaler="seedvr2-3b:noise=3"), "rocm_video_chained_noise")
        self.assert_conflict(self.plan(upscaler="relayvsr:seed=-1"), "rocm_video_chained_seed")
        self.assert_conflict(self.plan(upscaler="seedvr2-3b", upscaler_detail=0.5),
                             "rocm_video_upscale_unsupported_field")
        self.assert_conflict(self.plan(upscaler="relayvsr", upscaler_tile=128),
                             "rocm_video_upscale_seedvr2")
        self.assert_conflict(self.plan(upscaler="relayvsr", upscaler_color_fix="wavelet"),
                             "rocm_video_upscale_seedvr2")
        self.assert_conflict(self.plan(upscaler="unknown_model_xyz"), "rocm_video_chained_model")
        self.assert_conflict(self.plan(upscaler="relayvsr", color_match="reinhard"), "rocm_video_post")

    def test_rejects_latent_mutex_and_nonstandard_routes(self):
        both = self.plan(upscaler="relayvsr", latent_upscaler="3d_conv_v1",
                         latent_upscaler_mode="split")
        self.assertFalse(both["ok"])
        ids = [c["id"] for c in both["conflicts"]]
        self.assertIn("rocm_video_chained_latent_mutex", ids)
        self.assertIn("rocm_video_latent_upscaler_post_mutex", ids)
        self.assertEqual(both["cmd"], [])
        self.assertNotIn("--upscaler", both["cmd"])
        self.assertNotIn("--latent-upscaler", both["cmd"])

        canvas = self.root / "canvas clip.mp4"
        mask = self.root / "mask clip.mp4"
        clip = self.root / "extend clip.mp4"
        dub = self.root / "dub clip.mp4"
        for fp in (canvas, mask, clip, dub):
            fp.write_bytes(b"fake mp4")
        inpaint = self.plan(video_submode="inpaint", canvas_path=str(canvas), mask_path=str(mask),
                            upscaler="relayvsr")
        self.assertFalse(inpaint["ok"])
        self.assertIn("rocm_inpaint_post", [c["id"] for c in inpaint["conflicts"]])
        self.assertEqual(inpaint["cmd"], [])
        extend = self.plan(video_submode="extend", extend_clip=str(clip), upscaler="relayvsr")
        self.assertFalse(extend["ok"])
        self.assertIn("rocm_video_extend_post_mutex", [c["id"] for c in extend["conflicts"]])
        self.assertEqual(extend["cmd"], [])
        dub_plan = self.plan(video_submode="dub", dub_video=str(dub), upscaler="relayvsr")
        self.assertFalse(dub_plan["ok"])
        self.assertIn("rocm_dub_unsupported", [c["id"] for c in dub_plan["conflicts"]])
        self.assertNotIn("--upscaler", dub_plan["cmd"])
        # Off upscaler remains accepted on the same non-standard routes.
        self.assertTrue(self.plan(video_submode="inpaint", canvas_path=str(canvas), mask_path=str(mask),
                                  diff_diffusion="off")["ok"])

    def test_preview_plan_and_worker_chain(self):
        fake_tela = self.root / "bin 目录" / "tela"
        fake_tela.parent.mkdir(parents=True, exist_ok=True)
        fake_tela.write_bytes(b"fake tela")
        with patch.object(studio, "TELA_EXE", fake_tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True):
            preview = self.preview(upscaler="relayvsr")
            self.assertTrue(preview["ok"], preview["conflicts"])
            self.assertNotIn("cmd", preview)
            self.assertTrue(preview["readiness"]["ready"], preview["readiness"])
        preview = self.preview(upscaler="relayvsr")
        self.assertTrue(preview["ok"], preview["conflicts"])
        self.assertNotIn("cmd", preview)
        eff = preview["effective"]
        self.assertEqual(eff["upscaler_family"], "relayvsr")
        self.assertTrue(eff["chained"])
        self.assertEqual(eff["output_size"], "512x512")
        self.assertEqual(eff["model"], "relayvsr")
        self.assertFalse(eff["device_validated"])
        self.assertFalse(eff["chained_device_validated"])
        bad_preview = self.preview(upscaler="seedvr2-7b")
        self.assertFalse(bad_preview["readiness"]["ready"])
        self.assertTrue(any("7B" in r for r in bad_preview["readiness"]["reasons"]))
        mutex_preview = self.preview(upscaler="seedvr2-3b", latent_upscaler="3d_conv_v1")
        self.assertFalse(mutex_preview["readiness"]["ready"])
        self.assertTrue(any("互斥" in r for r in mutex_preview["readiness"]["reasons"]))

        req = studio.VideoGenReq(
            prompt="一只猫", aspect="custom", size="256x256", seconds=1, seed=12345,
            video_submode="standard", audio_mode="generate", steps=25, shift="6/3",
            cfg=1.0, lora="none", upscaler="relayvsr",
        )
        captured = {}

        def fake_render(cmd, *, env, capture_tela_hud, video_profile):
            captured["cmd"] = list(cmd)
            captured["env"] = dict(env)
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"fake chained mp4")
            return 0

        with tempfile.TemporaryDirectory(prefix="rocm chained out-") as out_root, \
             patch.object(studio, "OUTPUT_DIR", Path(out_root)), \
             patch.object(studio, "_safe_tela_io_dir", return_value=Path(out_root)), \
             patch.object(studio, "_refresh_doc_if_queued_stale", return_value=self.doc), \
             patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: f"/tools with space/{name}"), \
             patch.object(studio, "probe_media_file", return_value=dict(self.probe_output)), \
             patch.object(studio.TASKS, "run_cmd", side_effect=fake_render), \
             patch.object(studio.TASKS, "log"), \
             patch.object(studio.TASKS, "last_tela_error", return_value=""), \
             patch.object(studio, "_record_last_run"):
            (Path(out_root) / "videos").mkdir()
            result = studio._worker_gen_video(req, self.cfg, self.doc)
            cmd = captured["cmd"]
            spec = validate_chained_argv(cmd)
            self.assertEqual(cmd.count("--upscaler"), 1)
            self.assertEqual(cmd.count("--seed"), 1)
            self.assertNotIn("--latent-upscaler", cmd)
            self.assertEqual(captured["env"].get("TELA_VIDEO_PROFILE"), "1")
            out_path = Path(result["path"])
            meta = json.loads(out_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["upscaler"], spec)
            self.assertEqual(meta["upscaler_family"], "relayvsr")
            self.assertEqual(meta["base_size"], "256x256")
            self.assertEqual(meta["size"], "512x512")
            self.assertEqual(meta["params"]["upscaler"], "relayvsr")
            self.assertTrue(meta["chained"])
            self.assertEqual(meta["upscaler_scale"], 2.0)
            self.assertEqual(meta["output_size"], "512x512")
            self.assertFalse(meta["chained_device_validated"])
            self.assertEqual(result["size"], "512x512")

    def test_status_capabilities_and_readiness(self):
        scan = self._make_scan()
        rp._rocm_image_status(scan, self.doc["capabilities"], gpu_arch="gfx1100")
        self.assertTrue(scan["rocm_video_chained_supported"])
        self.assertEqual(scan["rocm_video_chained_models"], ["relayvsr", "seedvr2-3b"])
        self.assertEqual(scan["rocm_video_chained_scales"], [2, 4])
        self.assertEqual(scan["rocm_video_chained_upscalers"], {"relayvsr": [2, 4], "seedvr2-3b": [2]})
        self.assertEqual(scan["rocm_video_chained_routes"], ["text_to_video", "fl2va", "ref2va"])
        self.assertEqual(scan["rocm_video_chained_audio"], "preserve_generated")
        self.assertFalse(scan["rocm_video_chained_intermediate_lossy"])
        self.assertFalse(scan["rocm_video_chained_device_validated"])
        self.assertTrue(scan["rocm_seedvr2_chained"])
        self.assertTrue(scan["rocm_video_chained_ready"])
        self.assertTrue(scan["ready_for_video_chained"])
        self.assertEqual(scan["rocm_video_chained_ready_models"], ["relayvsr", "seedvr2-3b"])
        self.assertEqual(scan["rocm_video_chained_ready_scales"], [2, 4])
        self.assertEqual(scan["rocm_video_chained_ready_scales_by_model"],
                         {"relayvsr": [2, 4], "seedvr2-3b": [2]})
        # Standalone video upscale stays available on the new chained-capable engine.
        self.assertIsNotNone(rp._rocm_video_upscale_capability({"capabilities": self.doc["capabilities"]}))
        self.assertTrue(scan["ready_for_upscale"])

        missing_scan = self._make_scan(seed3b=False)
        rp._rocm_image_status(missing_scan, self.doc["capabilities"], gpu_arch="gfx1100")
        self.assertTrue(missing_scan["rocm_video_chained_supported"])
        self.assertTrue(missing_scan["rocm_video_chained_ready"])
        self.assertEqual(missing_scan["rocm_video_chained_ready_models"], ["relayvsr"])
        self.assertEqual(missing_scan["rocm_video_chained_ready_scales"], [2, 4])
        self.assertTrue(any("seedvr2-3b" in token for token in missing_scan["rocm_video_chained_missing"]))

        old_scan = self._make_scan()
        old_caps = copy.deepcopy(self.doc["capabilities"])
        old_caps.pop("video_upscale")
        rp._rocm_image_status(old_scan, old_caps, gpu_arch="gfx1100")
        self.assertFalse(old_scan["rocm_video_chained_supported"])
        self.assertEqual(old_scan["rocm_video_chained_models"], [])
        self.assertEqual(old_scan["rocm_video_chained_scales"], [])
        self.assertFalse(old_scan["rocm_video_chained_ready"])
        self.assertFalse(old_scan["rocm_seedvr2_chained"])
        self.assertEqual(old_scan["rocm_video_chained_ready_models"], [])
        self.assertEqual(old_scan["rocm_video_chained_ready_scales"], [])
        self.assertFalse(old_scan["ready_for_video_chained"])


if __name__ == "__main__":
    unittest.main()
