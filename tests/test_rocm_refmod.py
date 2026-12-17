# -*- coding: utf-8 -*-
"""ROCm visual RefMod build / render contract tests.

Covers the engine `tela refmod` argv contract, repeated ``--refmod`` render
flags, capability gating / readable rejections, model scanning and the
no-refmod regression baseline.
"""
import copy
import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from studio import app as studio
from studio import model_registry
from studio.compilers import rocm_pipelines as rp
from studio.compilers import specs_features as sf


def _write_safetensors(path: Path, meta=None, tensors=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header_obj = dict(tensors or {})
    if meta is not None:
        header_obj["__metadata__"] = meta
    max_end = 0
    for val in header_obj.values():
        if isinstance(val, dict):
            offs = val.get("data_offsets")
            if isinstance(offs, list) and len(offs) == 2 and isinstance(offs[1], int):
                max_end = max(max_end, offs[1])
    raw = json.dumps(header_obj, ensure_ascii=False).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        f.write(b"\x00" * max(max_end, 16))


def _video_meta(**overrides):
    meta = {
        "probed": True, "width": 256, "height": 256, "fps": 24.0,
        "duration": 1.0, "video_duration": 1.0, "nb_frames": 24,
        "has_audio": True, "audio_channels": 2,
        "video_start": 0.0, "audio_start": 0.0,
        "stream_timestamps_checked": True, "rotation": 0,
        "suggested_aspect": "1:1", "suggested_size": "256x256",
    }
    meta.update(overrides)
    return meta


def _rocm_caps():
    return {
        "video": True, "text_to_video": True, "video_audio": True,
        "image_to_video": True, "video_keyframes": True,
        "reference_to_video": True, "video_reference_files": True,
        "video_attention": ["bf16", "bf16-wmma", "ck-int8-tiled", "ck-sol-tiled"],
        "video_step_cache": ["off", "tea", "taylor"],
        "video_czx15": True, "video_czx15_fast": True,
        "video_lightx2v_fl2va_8step": True, "video_lightx_fast": True,
        "video_pika_ref2va_6step": True, "video_pika_fast": True,
        "video_inpaint": True, "video_inpaint_device_validated": False,
        "video_dub": True, "video_dub_device_validated": False,
        "video_extend": {
            "supported": True, "cli": "render --extend",
            "rejected_modifiers": [], "soft": True,
        },
        "latent_upscaler": True, "latent_upscaler_device_validated": False,
        "latent_upscaler_modes": ["split", "refine", "upscale_only"],
        "latent_upscaler_weights": ["f16", "bf16", "f32"],
        "latent_upscaler_models": ["minimax_h3_latent_upscaler_3d_conv_v1_bf16"],
        "latent_upscaler_folder": "latent_upscale_models",
        "inpaint": True, "dit_quant": ["w4a8", "int8"], "upscale": False,
        "refmod": True, "refmod_build": True, "refmod_render": True,
        "refmod_visual": True, "refmod_audio": False,
        "refmod_device_validated": False,
        "refmod_formats": ["safetensors"],
        "refmod_dtypes": ["bf16", "f16", "f32"],
        "refmod_max_bundle_members": 16,
        "refmod_max_copies": 10,
        "refmod_folder": "refmods",
        "refmod_supported_routes": ["FL2VA", "Ref2VA"],
        "refmod_rejected_routes": [
            "audio_refmod", "remake", "inpaint", "extend", "dub", "chained_upscaler",
        ],
        "refmod_cli": "tela refmod --ref IMAGE[:size] -o NAME",
        "refmod_render_cli": "tela render --refmod NAME[:strength[:copies]]",
    }


class RocmRefmodTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="rocm refmod-")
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
        self.first = self.media_dir / "first frame.png"
        self.last = self.media_dir / "last frame.png"
        self.canvas = self.media_dir / "canvas clip.mp4"
        self.mask = self.media_dir / "mask image.png"
        self.video = self.media_dir / "clip with space.mp4"
        self.dub_video = self.media_dir / "dub source.mp4"
        self.audio = self.media_dir / "voice.wav"
        for fp in (self.image, self.first, self.last, self.mask):
            fp.write_bytes(b"fake image")
        for fp in (self.canvas, self.video, self.dub_video):
            fp.write_bytes(b"fake video")
        self.audio.write_bytes(b"fake audio")

        self.tela = self.root / "bin dir" / "tela"
        self.tela.parent.mkdir(parents=True)
        self.tela.write_bytes(b"fake tela")

        refmod_dir = self.models_dir / "refmods"
        _write_safetensors(
            refmod_dir / "la_dama_1mp.safetensors",
            meta={"refmod_meta": json.dumps({
                "kind": "image", "concept": "character", "name": "La Dama",
                "description": "red dress", "retention": "fully_preserved",
            })},
            tensors={"latent": {"dtype": "F16", "shape": [1, 24, 4, 32, 32], "data_offsets": [0, 2]}},
        )
        _write_safetensors(
            refmod_dir / "female_nurse.safetensors",
            meta={"refmod_meta": json.dumps({"kind": "video", "concept": "character", "name": "Nurse"})},
            tensors={"latent": {"dtype": "F16", "shape": [1, 24, 2, 16, 16], "data_offsets": [0, 2]}},
        )
        _write_safetensors(
            refmod_dir / "hero.safetensors",
            meta={"refmod_meta": json.dumps({"kind": "image", "concept": "character", "name": "Hero"})},
            tensors={"latent": {"dtype": "F16", "shape": [1, 24, 1, 16, 16], "data_offsets": [0, 2]}},
        )
        _write_safetensors(
            refmod_dir / "voice_only.safetensors",
            meta={"audio_refmod_meta": json.dumps({"kind": "audio", "concept": "audio", "name": "Voice"})},
            tensors={"audio_latent": {"dtype": "F16", "shape": [1, 32, 2, 8], "data_offsets": [0, 2]}},
        )
        _write_safetensors(
            refmod_dir / "mixed_pack.safetensors",
            meta={"refmod_meta": json.dumps({
                "kind": "bundle",
                "members": [{"kind": "image"}, {"kind": "audio"}],
            })},
            tensors={
                "ref_0": {"dtype": "F16", "shape": [1, 24, 2, 16, 16], "data_offsets": [0, 2]},
                "audio_latent": {"dtype": "F16", "shape": [1, 32, 2, 4], "data_offsets": [0, 2]},
            },
        )
        self.refmod_scan = model_registry.scan_models_directory(self.models_dir)["available_refmods"]

        self.cfg = {
            "models_dir": str(self.models_dir),
            "text_quant": "auto",
            "comfyui_fallback": False,
            "ram_budget_mode": "custom",
            "ram_budget_custom_gb": 24,
            "vram_budget_mode": "custom",
            "vram_budget_custom_gb": 8.0,
            "spill_dir": "",
            "gpu_limit": 0,
        }
        self.doc = {
            "backend": "rocm", "hip_device_ok": True, "gpu_count": 1, "gpu_device": 0,
            "gpu_arch": "gfx1100", "vram_total_gb": 16, "vram_free_gb": 14,
            "tela_version": "0.5.3-rocm",
            "tela_caps": {"rocm_ck_sol_tiled": True, "ram_budget": True, "spill_dir": False,
                          "latent_upscaler": True, "ref_match_max": True},
            "capabilities": _rocm_caps(),
        }
        self.scan = {
            "available_dit": [
                {"filename": "minimax-h3-fl2va-int4.safetensors", "role": "fl2va",
                 "precision": "int4", "rocm_video_int4": True,
                 "abs_path": str(self.models_dir / "diffusion_models" / "fl2va model.safetensors")},
                {"filename": "minimax-h3-ref2va-int4.safetensors", "role": "ref2va",
                 "precision": "int4", "rocm_video_int4": True,
                 "abs_path": str(self.models_dir / "diffusion_models" / "ref2va model.safetensors")},
                {"filename": "minimax_h3_image_int8.safetensors", "role": "image",
                 "precision": "int8", "compatible": True,
                 "abs_path": str(self.models_dir / "diffusion_models" / "image model.safetensors")},
            ],
            "available_text_encoders": [
                {"filename": "qwen3vl_int8.safetensors", "precision": "int8",
                 "abs_path": str(self.models_dir / "text_encoders" / "qwen int8.safetensors")},
            ],
            "available_image_vaes": [
                {"filename": "image_vae.safetensors",
                 "abs_path": str(self.models_dir / "vae" / "image vae.safetensors")},
            ],
            "catalog": [
                {"id": "video_vae_int8", "installed": True,
                 "abs_path": str(self.models_dir / "vae" / "video vae int8.safetensors")},
                {"id": "audio_vae_fp32", "installed": True,
                 "abs_path": str(self.models_dir / "vae" / "audio vae fp32.safetensors")},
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
            "available_refmods": self.refmod_scan,
            "qwen_tokenizer_dir": str(self.tok_dir),
        }

    def _probe(self, path):
        p = Path(path).resolve()
        if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm", ".avi"):
            return _video_meta()
        if p == self.mask.resolve():
            return {"probed": True, "width": 256, "height": 256, "duration": 0.0,
                    "fps": 24.0, "nb_frames": 0, "has_audio": False}
        return {"probed": False}

    def _video_req(self, **overrides):
        data = {
            "prompt": "一只猫", "aspect": "custom", "size": "256x256", "seconds": 1,
            "seed": 12345, "video_submode": "standard", "audio_mode": "generate",
            "steps": 25, "shift": "6/3", "cfg": 1.0, "lora": "none",
            "latent_upscaler": "off",
        }
        data.update(overrides)
        return studio.VideoGenReq(**data)

    def _compile_video(self, doc=None, scan=None, is_preview=False, **overrides):
        req = self._video_req(**overrides)
        out = str(self.out_dir / "out.mp4")
        with patch.object(studio, "scan_models_directory", return_value=scan or self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda n: f"/tools with space/{n}"), \
             patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "probe_media_file", side_effect=self._probe):
            return studio.compile_video_plan(
                req, self.cfg, doc or self.doc, out_path_str=out, is_preview=is_preview)

    def _conflict_ids(self, plan):
        return {c["id"] for c in plan.get("conflicts") or []}

    def _refmod_specs(self, argv):
        out = []
        for i, tok in enumerate(argv):
            if tok == "--refmod" and i + 1 < len(argv):
                out.append(argv[i + 1])
        return out

    # ------------------------------------------------------------------ build
    def _build_scan(self):
        return {
            "available_text_encoders": [
                {"filename": "nested/qwen_w4a8.safetensors", "precision": "w4a8",
                 "abs_path": str(self.models_dir / "text_encoders" / "nested" / "qwen_w4a8.safetensors")},
            ],
            "catalog": [
                {"id": "video_vae_int8", "installed": True,
                 "abs_path": str(self.models_dir / "vae" / "nested" / "video_vae_int8.safetensors")},
                {"id": "audio_vae_fp32", "installed": True,
                 "abs_path": str(self.models_dir / "vae" / "nested" / "audio_vae_fp32.safetensors")},
            ],
            "available_refmods": self.refmod_scan,
        }

    def _build_doc(self, **caps_overrides):
        caps = _rocm_caps()
        caps.update(caps_overrides)
        return {
            "backend": "rocm", "gpu_device": 1, "gpu_count": 2,
            "gpu_arch": "gfx1100", "vram_total_gb": 16, "vram_free_gb": 14,
            "tela_version": "0.5.23-rocm",
            "tela_caps": {"ram_budget": True, "spill_dir": False, "ref_match_max": True},
            "capabilities": caps,
        }

    def _run_build(self, req, doc=None, cfg=None, scan=None, fail=False):
        recorded = []
        out_file = (Path((cfg or self.cfg)["models_dir"]) / "refmods" / f"{req.name}.safetensors")

        class _Tasks:
            def log(self, *a, **k):
                pass

            def run_cmd(self, cmd, env=None, **kw):
                recorded.append(list(cmd))
                if fail:
                    return 1
                _write_safetensors(out_file, tensors={"latent": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}})
                return 0

            def last_tela_error(self):
                return "boom"

        with patch.object(studio, "TASKS", _Tasks()), \
             patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "scan_models_directory", return_value=scan or self._build_scan()), \
             patch.object(studio, "_fallback_model_roots", return_value=[]), \
             patch.object(studio, "_tela_runtime_env", return_value={}):
            result = studio._worker_build_refmod(req, cfg or self.cfg, doc or self._build_doc())
        return result, recorded

    def test_build_refmod_visual_argv_matches_engine_contract(self):
        req = studio.RefModBuildReq(
            name="alice_pack",
            concept="character",
            description="red dress heroine",
            retention="strongly_retained",
            dtype="bf16",
            mask_path=str(self.mask),
            ref_items=[str(self.image), str(self.video)],
        )
        cfg = dict(self.cfg, text_quant="int4")
        res, recorded = self._run_build(req, cfg=cfg)
        self.assertTrue(res["ok"])
        self.assertEqual(res["refmod_name"], "alice_pack")
        self.assertEqual(res["filename"], "alice_pack.safetensors")
        argv = recorded[0]
        self.assertEqual(argv[0], str(self.tela))
        self.assertEqual(argv[1], "refmod")
        def value_of(flag):
            self.assertIn(flag, argv)
            return argv[argv.index(flag) + 1]
        self.assertEqual(value_of("--device"), "1")
        self.assertEqual(value_of("--models"), str(self.models_dir))
        self.assertEqual(value_of("--text-encoder"),
                         str(self.models_dir / "text_encoders" / "nested" / "qwen_w4a8.safetensors"))
        self.assertEqual(value_of("--quant"), "text=int4")
        self.assertEqual(value_of("--video-vae"),
                         str(self.models_dir / "vae" / "nested" / "video_vae_int8.safetensors"))
        self.assertEqual(value_of("--audio-vae"),
                         str(self.models_dir / "vae" / "nested" / "audio_vae_fp32.safetensors"))
        self.assertEqual(value_of("--vram-budget"), "8gb")
        self.assertEqual(value_of("--ram-budget"), "24gb")
        refs = [argv[i + 1] for i, tok in enumerate(argv) if tok == "--ref"]
        self.assertEqual(refs, [f"{self.image}:1mp", str(self.video)])
        self.assertEqual(value_of("--mask"), str(self.mask))
        self.assertEqual(value_of("--concept"), "character")
        self.assertEqual(value_of("--description"), "red dress heroine")
        self.assertEqual(value_of("--retention"), "strongly_retained")
        self.assertEqual(value_of("--dtype"), "bf16")
        self.assertEqual(argv[-4:], ["--name", "alice_pack", "-o", "alice_pack"])

    def test_build_refmod_rejects_audio_missing_capability_and_vae(self):
        req = studio.RefModBuildReq(name="alice_pack", ref_items=[str(self.image)])
        audio_req = studio.RefModBuildReq(name="alice_pack", ref_items=[str(self.audio)])
        audio_concept = studio.RefModBuildReq(name="alice_pack", concept="audio", ref_items=[str(self.image)])
        for bad_req in (audio_req, audio_concept):
            with self.subTest(req=bad_req):
                with self.assertRaises(RuntimeError) as ctx:
                    self._run_build(bad_req)
                self.assertIn("音频 RefMod", str(ctx.exception))
        with self.assertRaises(RuntimeError) as ctx:
            self._run_build(req, doc=self._build_doc(refmod_build=False))
        self.assertIn("refmod_build", str(ctx.exception))
        with self.assertRaises(RuntimeError) as ctx:
            self._run_build(req, doc=self._build_doc(refmod=False))
        self.assertIn("RefMod", str(ctx.exception))
        no_vae_scan = self._build_scan()
        no_vae_scan["catalog"] = []
        with self.assertRaises(RuntimeError) as ctx:
            self._run_build(req, scan=no_vae_scan)
        self.assertIn("视频 VAE", str(ctx.exception))
        with self.assertRaises(RuntimeError) as ctx:
            self._run_build(studio.RefModBuildReq(name="alice_pack", ref_items=[]))
        self.assertIn("参考图像、视频", str(ctx.exception))
        with self.assertRaises(RuntimeError) as ctx:
            self._run_build(studio.RefModBuildReq(
                name="alice_pack", ref_items=[str(self.media_dir / "missing.png")]))
        self.assertIn("找不到参考素材", str(ctx.exception))
        with self.assertRaises(RuntimeError) as ctx:
            self._run_build(req, fail=True)
        self.assertIn("编译 RefMod 失败", str(ctx.exception))

    def test_start_build_refmod_service_rejects_audio_and_capability(self):
        doc = {"backend": "rocm", "tela_version": "0.5.23-rocm", "capabilities": _rocm_caps()}
        with patch.object(studio, "load_config", return_value=self.cfg), \
             patch.object(studio, "run_tela_doctor", return_value=doc):
            with self.assertRaises(studio.HTTPException) as ctx:
                studio.start_build_refmod_service(
                    studio.RefModBuildReq(name="v", ref_items=[str(self.audio)]))
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("音频 RefMod", str(ctx.exception.detail))
        bad_doc = dict(doc, capabilities=dict(_rocm_caps(), refmod_build=False))
        with patch.object(studio, "load_config", return_value=self.cfg), \
             patch.object(studio, "run_tela_doctor", return_value=bad_doc):
            with self.assertRaises(studio.HTTPException) as ctx:
                studio.start_build_refmod_service(
                    studio.RefModBuildReq(name="v", ref_items=[str(self.image)]))
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("refmod_build", str(ctx.exception.detail))

    def test_start_build_refmod_service_rocm_010_passes_capability_gate_via_http(self):
        """ROCm 0.1.0-rocm must pass POST /api/refmod via capabilities, not upstream semver."""
        payload = {
            "name": "hero_rocm",
            "concept": "character",
            "ref_items": [str(self.image)],
        }
        variants = (
            ("backend", {"backend": "rocm", "tela_version": "0.1.0-rocm",
                         "capabilities": _rocm_caps()}),
            ("rocm_version_tag", {"backend": "cuda", "tela_version": "0.1.0-rocm",
                                  "capabilities": _rocm_caps()}),
            ("capabilities_declared", {"backend": "cuda", "tela_version": "0.1.0",
                                       "capabilities": _rocm_caps()}),
        )
        for label, doc in variants:
            with self.subTest(variant=label):
                class _Tasks:
                    def __init__(self):
                        self.started = []

                    def start_task(self, *args, **kwargs):
                        self.started.append((args, kwargs))

                tasks = _Tasks()
                with patch.object(studio, "load_config", return_value=self.cfg), \
                     patch.object(studio, "run_tela_doctor", return_value=doc), \
                     patch.object(studio, "TASKS", tasks):
                    resp = TestClient(studio.app).post("/api/refmod", json=payload)
                self.assertEqual(resp.status_code, 200, resp.text)
                self.assertEqual(resp.json(), {"ok": True})
                self.assertEqual(len(tasks.started), 1)
                args, _ = tasks.started[0]
                self.assertEqual(args[0], "refmod")
                self.assertIs(args[2], studio._worker_build_refmod)
                self.assertEqual(args[3].name, "hero_rocm")
                self.assertEqual(args[5]["tela_version"], doc["tela_version"])

        # The worker itself also builds with the ROCm 0.1.0-rocm doc.
        doc = self._build_doc()
        doc["tela_version"] = "0.1.0-rocm"
        res, recorded = self._run_build(
            studio.RefModBuildReq(name="hero_rocm", ref_items=[str(self.image)]), doc=doc)
        self.assertTrue(res["ok"])
        self.assertEqual(res["refmod_name"], "hero_rocm")
        self.assertEqual(recorded[0][1], "refmod")

    def test_start_build_refmod_service_rocm_010_missing_capability_rejected(self):
        payload = {"name": "hero_rocm", "ref_items": [str(self.image)]}
        no_build = {k: v for k, v in _rocm_caps().items() if k != "refmod_build"}
        cases = (
            ("empty_caps", {"backend": "rocm", "tela_version": "0.1.0-rocm",
                            "capabilities": {}}),
            ("no_caps_key", {"backend": "rocm", "tela_version": "0.1.0-rocm"}),
            ("missing_refmod_build", {"backend": "rocm", "tela_version": "0.1.0-rocm",
                                      "capabilities": no_build}),
        )
        for label, doc in cases:
            with self.subTest(case=label):
                class _Tasks:
                    def __init__(self):
                        self.started = []

                    def start_task(self, *args, **kwargs):
                        self.started.append((args, kwargs))

                tasks = _Tasks()
                with patch.object(studio, "load_config", return_value=self.cfg), \
                     patch.object(studio, "run_tela_doctor", return_value=doc), \
                     patch.object(studio, "TASKS", tasks):
                    resp = TestClient(studio.app).post("/api/refmod", json=payload)
                self.assertEqual(resp.status_code, 400, resp.text)
                detail = str(resp.json().get("detail", ""))
                self.assertIn("refmod_build", detail)
                self.assertNotIn("v0.5.0+", detail)
                self.assertEqual(tasks.started, [])

        # Worker capability gate matches the service for the same ROCm doc.
        doc = self._build_doc(refmod_build=False)
        doc["tela_version"] = "0.1.0-rocm"
        with self.assertRaises(RuntimeError) as ctx:
            self._run_build(
                studio.RefModBuildReq(name="hero_rocm", ref_items=[str(self.image)]), doc=doc)
        self.assertIn("refmod_build", str(ctx.exception))

    def test_start_build_refmod_service_rocm_010_rejects_audio_not_version_gate(self):
        doc = {"backend": "rocm", "tela_version": "0.1.0-rocm", "capabilities": _rocm_caps()}
        bad_payloads = (
            {"name": "voice_mod", "concept": "character", "ref_items": [str(self.audio)]},
            {"name": "voice_mod", "concept": "audio", "ref_items": [str(self.image)]},
        )
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                class _Tasks:
                    def __init__(self):
                        self.started = []

                    def start_task(self, *args, **kwargs):
                        self.started.append((args, kwargs))

                tasks = _Tasks()
                with patch.object(studio, "load_config", return_value=self.cfg), \
                     patch.object(studio, "run_tela_doctor", return_value=doc), \
                     patch.object(studio, "TASKS", tasks):
                    resp = TestClient(studio.app).post("/api/refmod", json=payload)
                self.assertEqual(resp.status_code, 400, resp.text)
                detail = str(resp.json().get("detail", ""))
                self.assertIn("音频 RefMod", detail)
                self.assertNotIn("v0.5.0+", detail)
                self.assertEqual(tasks.started, [])

        # Worker validation order on ROCm 0.1.0-rocm: audio rejected, no VAE error leak.
        doc = self._build_doc()
        doc["tela_version"] = "0.1.0-rocm"
        with self.assertRaises(RuntimeError) as ctx:
            self._run_build(
                studio.RefModBuildReq(name="voice_mod", ref_items=[str(self.audio)]), doc=doc)
        self.assertIn("音频 RefMod", str(ctx.exception))
        no_vae_scan = self._build_scan()
        no_vae_scan["catalog"] = []
        with self.assertRaises(RuntimeError) as ctx:
            self._run_build(
                studio.RefModBuildReq(name="hero_rocm", ref_items=[str(self.image)]),
                doc=doc, scan=no_vae_scan)
        self.assertIn("视频 VAE", str(ctx.exception))

    def test_start_build_refmod_service_upstream_old_tela_still_rejected(self):
        old_doc = {"backend": "cuda", "tela_version": "0.4.9"}
        payload = {"name": "hero_upstream", "ref_items": [str(self.image)]}
        with patch.object(studio, "load_config", return_value=self.cfg), \
             patch.object(studio, "run_tela_doctor", return_value=old_doc):
            resp = TestClient(studio.app).post("/api/refmod", json=payload)
        self.assertEqual(resp.status_code, 400, resp.text)
        detail = str(resp.json().get("detail", ""))
        self.assertIn("构建 RefMod 潜空间模块需 tela v0.5.0+", detail)

        # Non-ROCm upstream Tela >= 0.5.0 keeps the existing accepted behavior.
        class _Tasks:
            def __init__(self):
                self.started = []

            def start_task(self, *args, **kwargs):
                self.started.append((args, kwargs))

        tasks = _Tasks()
        new_doc = {"backend": "cuda", "tela_version": "0.5.1"}
        with patch.object(studio, "load_config", return_value=self.cfg), \
             patch.object(studio, "run_tela_doctor", return_value=new_doc), \
             patch.object(studio, "TASKS", tasks):
            resp = TestClient(studio.app).post("/api/refmod", json=payload)
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(len(tasks.started), 1)

    # ----------------------------------------------------------------- render
    def test_render_ref2va_refmod_only_repeated_in_order(self):
        plan = self._compile_video(refmods=[
            {"name": "la_dama_1mp", "strength": 0.8},
            "female_nurse:0.65:2",
            "la_dama_1mp:0.4:3",
        ])
        self.assertTrue(plan["ok"], plan["conflicts"])
        self.assertFalse(plan["has_errors"], plan["conflicts"])
        argv = plan["cmd"]
        specs = self._refmod_specs(argv)
        self.assertEqual(specs, [
            "la_dama_1mp:0.8",
            "female_nurse:0.65:2",
            "la_dama_1mp:0.4:3",
        ])
        self.assertEqual(argv.count("--refmod"), 3)
        self.assertEqual(plan["effective"]["rocm_workflow"], "Ref2VA")
        self.assertEqual(plan["effective"]["refmods"], specs)
        self.assertIn("RefMod ×3", plan["vram_plan"]["summary"])
        self.assertNotIn("--ref", argv)

    def test_render_fl2va_with_keyframes_and_refmod(self):
        plan = self._compile_video(
            video_submode="fl2va",
            first_frame=str(self.first),
            last_frame=str(self.last),
            refmods=["hero:0.9"],
        )
        self.assertTrue(plan["ok"], plan["conflicts"])
        argv = plan["cmd"]
        self.assertEqual(self._refmod_specs(argv), ["hero:0.9"])
        self.assertIn("--first-frame", argv)
        self.assertIn("--last-frame", argv)
        self.assertEqual(plan["effective"]["rocm_workflow"], "FL2VA")
        self.assertLess(argv.index("--last-frame"), argv.index("--refmod"))

    def test_render_ref2va_raw_refs_with_refmod(self):
        plan = self._compile_video(
            video_submode="multiref",
            ref_items=[str(self.image)],
            refmods=["hero"],
        )
        self.assertTrue(plan["ok"], plan["conflicts"])
        argv = plan["cmd"]
        self.assertIn("--ref", argv)
        self.assertEqual(self._refmod_specs(argv), ["hero"])
        self.assertEqual(plan["effective"]["rocm_workflow"], "Ref2VA")
        self.assertEqual(plan["effective"]["reference_videos"], 0)
        self.assertEqual(plan["effective"]["visual_inputs"], 1)

    def test_render_standard_single_image_with_refmod(self):
        plan = self._compile_video(ref_image=str(self.first), refmods=["hero:0.9"])
        self.assertTrue(plan["ok"], plan["conflicts"])
        argv = plan["cmd"]
        self.assertIn("--first-frame", argv)
        self.assertEqual(self._refmod_specs(argv), ["hero:0.9"])
        self.assertEqual(plan["effective"]["rocm_workflow"], "I2VA")

    def test_render_refmod_none_clears_previous_entries(self):
        plan = self._compile_video(refmods=["hero:0.9", "none", "la_dama_1mp:0.5:2"])
        self.assertTrue(plan["ok"], plan["conflicts"])
        self.assertEqual(self._refmod_specs(plan["cmd"]), ["la_dama_1mp:0.5:2"])
        self.assertEqual(plan["effective"]["refmods"], ["la_dama_1mp:0.5:2"])
        cleared = self._compile_video(refmods=["hero", "none"])
        self.assertTrue(cleared["ok"], cleared["conflicts"])
        self.assertNotIn("--refmod", cleared["cmd"])
        self.assertNotIn("refmods", cleared["effective"])

    def test_render_refmod_with_latent_upscaler_allowed(self):
        plan = self._compile_video(
            refmods=["hero:0.9"],
            latent_upscaler="minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        )
        self.assertTrue(plan["ok"], plan["conflicts"])
        self.assertIn("--refmod", plan["cmd"])
        self.assertIn("--latent-upscaler", plan["cmd"])

    def test_refmod_rejections_capability_audio_missing_invalid(self):
        # Missing capability declaration / render gate.
        for caps_update in ({"refmod": False}, {"refmod_render": False}, {"refmod_visual": False}):
            doc = copy.deepcopy(self.doc)
            doc["capabilities"].update(caps_update)
            with self.subTest(caps=caps_update):
                plan = self._compile_video(doc=doc, refmods=["hero"])
                self.assertTrue(plan["has_errors"])
                self.assertIn("rocm_refmod_capability", self._conflict_ids(plan))
                self.assertEqual(plan["cmd"], [])
        # Audio-only RefMod.
        plan = self._compile_video(refmods=["voice_only"])
        self.assertIn("rocm_refmod_audio", self._conflict_ids(plan))
        self.assertIn("纯音频", " ".join(c["message"] for c in plan["conflicts"]))
        self.assertEqual(plan["cmd"], [])
        # Missing module / missing explicit file.
        for spec in ("ghost_mod", str(self.media_dir / "ghost.safetensors")):
            with self.subTest(spec=spec):
                plan = self._compile_video(refmods=[spec])
                self.assertIn("rocm_refmod_missing", self._conflict_ids(plan))
                self.assertEqual(plan["cmd"], [])
        # Invalid strength / copies / spec.
        for spec in ("hero:1.5", "hero:-0.1", "hero:abc", "hero:1:0", "hero:1:11", "hero:1:2.5", "a:b:c:d"):
            with self.subTest(spec=spec):
                plan = self._compile_video(refmods=[spec])
                self.assertIn("rocm_refmod_invalid", self._conflict_ids(plan))
                self.assertEqual(plan["cmd"], [])

    def test_refmod_rejected_on_nonstandard_routes(self):
        # Chained pixel upscaler mutex.
        plan = self._compile_video(refmods=["hero"], upscaler="relayvsr", upscaler_scale=2.0)
        self.assertIn("rocm_video_chained_refmod_mutex", self._conflict_ids(plan))
        self.assertEqual(plan["cmd"], [])
        # Inpaint.
        plan = self._compile_video(
            video_submode="inpaint", canvas_path=str(self.canvas),
            mask_path=str(self.mask), refmods=["hero"])
        self.assertIn("rocm_inpaint_inputs", self._conflict_ids(plan))
        self.assertIn("RefMod", " ".join(c["message"] for c in plan["conflicts"]))
        self.assertEqual(plan["cmd"], [])
        # Extend.
        plan = self._compile_video(
            video_submode="extend", extend_clip=str(self.video),
            extend_frames=24, refmods=["hero"])
        self.assertIn("rocm_video_extend_input_mutex", self._conflict_ids(plan))
        self.assertIn("RefMod", " ".join(c["message"] for c in plan["conflicts"]))
        self.assertEqual(plan["cmd"], [])
        # Dub.
        plan = self._compile_video(
            video_submode="dub", dub_video=str(self.dub_video), refmods=["hero"])
        self.assertIn("rocm_dub_unsupported", self._conflict_ids(plan))
        self.assertFalse(plan["ok"])
        self.assertIn("RefMod", " ".join(c["message"] for c in plan["conflicts"]))
        self.assertNotIn("--refmod", plan["cmd"])
        # Storyboard / shots sub-route is not part of standard FL2VA/Ref2VA.
        plan = self._compile_video(
            video_submode="shots", refmods=["hero"],
            shots=[{"prompt": "shot", "seconds": 1.0, "refmod": ["hero"]}])
        self.assertIn("rocm_video_input", self._conflict_ids(plan))
        self.assertIn("rocm_refmod_route", self._conflict_ids(plan))
        self.assertEqual(plan["cmd"], [])

    def test_refmod_rejected_for_swap_remake_and_image_generation(self):
        # Remake / swap still rejects RefMod explicitly.
        swap_doc = {
            "backend": "rocm", "hip_device_ok": True, "gpu_count": 1, "gpu_device": 0,
            "gpu_arch": "gfx1100", "vram_total_gb": 16, "tela_version": "0.5.3-rocm",
            "capabilities": {
                "swap": True, "swap_engines": ["viggle_swap"],
                "swap_cli": "remake-swap",
                "swap_attention": ["bf16", "bf16-wmma", "int8", "ck-int8-tiled"],
            },
        }
        swap_scan = {
            "available_dit": [
                {"filename": "viggle-remake-swap-int4.safetensors", "role": "remake_swap",
                 "precision": "int4", "compatible": True,
                 "abs_path": str(self.models_dir / "diffusion_models" / "viggle-remake-swap-int4.safetensors")},
                {"filename": "minimax-h3-ref2va-int4.safetensors", "role": "ref2va",
                 "precision": "int4", "compatible": True,
                 "abs_path": str(self.models_dir / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors")},
            ],
            "available_text_encoders": [
                {"filename": "qwen3vl_32b_minimax_h3_w4a8.safetensors", "precision": "w4a8"},
            ],
            "catalog": [
                {"id": "video_vae_int8", "installed": True,
                 "abs_path": str(self.models_dir / "vae" / "video vae int8.safetensors")},
                {"id": "audio_vae_fp32", "installed": True,
                 "abs_path": str(self.models_dir / "vae" / "audio vae fp32.safetensors")},
            ],
            "qwen_tokenizer_dir": str(self.tok_dir),
            "available_refmods": self.refmod_scan,
            "available_loras": [],
        }
        req = studio.SwapGenReq(
            swap_engine="viggle_swap", checkpoint="auto", role_image=str(self.image),
            guide_video=str(self.video), aspect="auto", mp="0.98", size="auto",
            guide_mp="auto", attn_quant="auto", frames=39, seed=12345,
            role_desc="a woman", custom_prompt="", audio_mode="auto", lora="none",
            refmods=["hero:1.0"],
        )
        with patch.object(studio, "scan_models_directory", return_value=swap_scan), \
             patch.object(studio, "find_tool", side_effect=lambda n: f"/tools with space/{n}"), \
             patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "probe_media_file", side_effect=self._probe):
            swap_plan = studio.compile_swap_plan(
                req, self.cfg, swap_doc, clip_dur=1.0, target_size="256x256", is_preview=False)
        self.assertIn("rocm_swap_unsupported", self._conflict_ids(swap_plan))
        self.assertFalse(swap_plan["ok"])
        self.assertIn("RefMod", " ".join(c["message"] for c in swap_plan["conflicts"]))
        self.assertNotIn("--refmod", swap_plan["cmd"])

        # Still-image generation rejects RefMod and clears the command.
        img_req = studio.ImageGenReq(prompt="portrait", refmods=["hero:0.9"])
        with patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda n: f"/tools with space/{n}"), \
             patch.object(studio, "TELA_EXE", self.tela), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True):
            img_plan = studio.compile_image_plan(
                img_req, self.cfg, self.doc, out_path_str=str(self.out_dir / "out.png"),
                is_preview=False)
        self.assertIn("rocm_image_refmod", self._conflict_ids(img_plan))
        self.assertEqual(img_plan["cmd"], [])
        self.assertNotIn("--refmod", img_plan["cmd"])

    # -------------------------------------------------------------- capability
    def test_capability_gate_contract_and_status_fields(self):
        caps = _rocm_caps()
        contract = rp._rocm_refmod_contract(caps)
        self.assertTrue(contract["declared"])
        self.assertTrue(contract["build"])
        self.assertTrue(contract["render"])
        self.assertTrue(contract["visual"])
        self.assertFalse(contract["audio"])
        self.assertFalse(contract["device_validated"])
        self.assertEqual(contract["formats"], ["safetensors"])
        self.assertEqual(contract["dtypes"], ["bf16", "f16", "f32"])
        self.assertEqual(contract["max_copies"], 10)
        self.assertEqual(contract["max_bundle_members"], 16)
        self.assertEqual(contract["folder"], "refmods")
        self.assertEqual(contract["supported_routes"], ["FL2VA", "Ref2VA"])
        self.assertIn("audio_refmod", contract["rejected_routes"])
        self.assertIn("chained_upscaler", contract["rejected_routes"])
        self.assertIsNotNone(rp._rocm_refmod_capability(self.doc))
        self.assertIsNotNone(rp._rocm_refmod_build_capability(self.doc))
        self.assertTrue(rp._rocm_workflow_supported(caps, "refmod_render"))
        self.assertTrue(rp._rocm_workflow_supported(caps, "refmod_build"))

        # Independent build/render gates.
        render_only = dict(caps, refmod_build=False)
        self.assertIsNotNone(rp._rocm_refmod_capability({"capabilities": render_only}))
        self.assertIsNone(rp._rocm_refmod_build_capability({"capabilities": render_only}))
        build_only = dict(caps, refmod_render=False)
        self.assertIsNone(rp._rocm_refmod_capability({"capabilities": build_only}))
        self.assertIsNotNone(rp._rocm_refmod_build_capability({"capabilities": build_only}))
        none_doc = {"capabilities": {k: v for k, v in caps.items() if not k.startswith("refmod")}}
        self.assertIsNone(rp._rocm_refmod_capability(none_doc))
        self.assertIsNone(rp._rocm_refmod_build_capability(none_doc))
        self.assertFalse(rp._rocm_workflow_supported(none_doc["capabilities"], "refmod_render"))
        self.assertIn("capabilities.refmod", rp._rocm_refmod_reason(none_doc))
        self.assertIn("capabilities.refmod_build", rp._rocm_refmod_build_reason(
            {"capabilities": render_only}))

        # Status gate surfaces refmod fields without breaking text/other fields.
        st = copy.deepcopy(self.scan)
        rp._rocm_image_status(st, caps, gpu_arch="gfx1100")
        gate = st["rocm_refmod_capability"]
        self.assertTrue(gate["refmod"])
        self.assertTrue(gate["refmod_build"])
        self.assertTrue(gate["refmod_render"])
        self.assertTrue(gate["refmod_visual"])
        self.assertFalse(gate["refmod_audio"])
        self.assertEqual(gate["refmod_formats"], ["safetensors"])
        self.assertEqual(gate["refmod_dtypes"], ["bf16", "f16", "f32"])
        self.assertEqual(gate["refmod_max_copies"], 10)
        self.assertEqual(gate["refmod_max_bundle_members"], 16)
        self.assertEqual(gate["refmod_folder"], "refmods")
        self.assertEqual(gate["refmod_cli"], "tela refmod --ref IMAGE[:size] -o NAME")
        self.assertEqual(gate["refmod_render_cli"], "tela render --refmod NAME[:strength[:copies]]")
        self.assertEqual(gate["refmod_supported_routes"], ["FL2VA", "Ref2VA"])
        self.assertIn("audio_refmod", gate["refmod_rejected_routes"])
        self.assertTrue(st["rocm_refmod_supported"])
        self.assertTrue(st["rocm_refmod_build_supported"])
        self.assertTrue(st["rocm_refmod_render_supported"])
        self.assertTrue(st["rocm_refmod_visual"])
        self.assertEqual(st["rocm_refmod_available"].count("voice_only"), 0)
        self.assertIn("hero", st["rocm_refmod_available"])
        self.assertIn("la_dama_1mp", st["rocm_refmod_available"])
        self.assertEqual(st["rocm_refmod_missing"], [])
        self.assertTrue(st["rocm_refmod_ready"])
        self.assertEqual(st["rocm_refmod_build_missing"], [])
        self.assertTrue(st["rocm_refmod_build_ready"])

        # Render-only engine: render ready but build blocked.
        st_render = copy.deepcopy(self.scan)
        rp._rocm_image_status(st_render, render_only, gpu_arch="gfx1100")
        self.assertTrue(st_render["rocm_refmod_render_supported"])
        self.assertFalse(st_render["rocm_refmod_build_supported"])
        self.assertEqual(st_render["rocm_refmod_missing"], [])
        self.assertTrue(st_render["rocm_refmod_ready"])
        self.assertEqual(st_render["rocm_refmod_build_missing"], ["capabilities.refmod_build"])
        self.assertFalse(st_render["rocm_refmod_build_ready"])

        # No refmod declaration: both blocked with readable missing keys.
        st_none = copy.deepcopy(self.scan)
        rp._rocm_image_status(st_none, none_doc["capabilities"], gpu_arch="gfx1100")
        self.assertEqual(st_none["rocm_refmod_missing"], ["capabilities.refmod"])
        self.assertFalse(st_none["rocm_refmod_ready"])
        self.assertEqual(st_none["rocm_refmod_build_missing"], ["capabilities.refmod"])
        self.assertFalse(st_none["rocm_refmod_build_ready"])

    # ------------------------------------------------------------------ scanner
    def test_model_scan_refmods_visual_audio_bundle_and_missing_dir(self):
        by_name = {r["name"]: r for r in self.refmod_scan}
        self.assertEqual(set(by_name), {
            "la_dama_1mp", "female_nurse", "hero", "voice_only", "mixed_pack",
        })
        visual = by_name["la_dama_1mp"]
        self.assertEqual(visual["kind"], "image")
        self.assertTrue(visual["has_visual"])
        self.assertFalse(visual["has_audio"])
        self.assertEqual(visual["tokens"], 4 * 16 * 16)
        self.assertEqual(visual["visual_items"], 1)
        self.assertEqual(visual["audio_items"], 0)
        self.assertEqual(visual["concept"], "character")
        self.assertEqual(visual["label"], "La Dama")
        self.assertEqual(visual["description"], "red dress")
        self.assertEqual(visual["retention"], "fully_preserved")

        audio = by_name["voice_only"]
        self.assertEqual(audio["kind"], "audio")
        self.assertFalse(audio["has_visual"])
        self.assertTrue(audio["has_audio"])
        self.assertEqual(audio["tokens"], 0)
        self.assertEqual(audio["audio_items"], 1)

        bundle = by_name["mixed_pack"]
        self.assertEqual(bundle["kind"], "bundle")
        self.assertTrue(bundle["has_visual"])
        self.assertTrue(bundle["has_audio"])
        self.assertEqual(bundle["tokens"], 2 * 8 * 8)
        self.assertEqual(bundle["visual_items"], 1)
        self.assertEqual(bundle["audio_items"], 1)

        # Missing refmods directory scans as an empty list without raising.
        missing_root = self.root / "models without refmods"
        missing_root.mkdir()
        missing_scan = model_registry.scan_models_directory(missing_root)
        self.assertEqual(missing_scan["available_refmods"], [])
        missing_dir_scan = model_registry.scan_models_directory(self.root / "does not exist")
        self.assertEqual(missing_dir_scan["available_refmods"], [])

        # Parser uses scanner metadata to flag audio-only RefMods.
        errs: list[str] = []
        entries = sf._parse_refmod_entries(
            ["la_dama_1mp:0.8", "voice_only"], scan_refmods=self.refmod_scan,
            strict=True, errors=errs)
        self.assertEqual(errs, [])
        self.assertTrue(entries[0]["has_visual"])
        self.assertFalse(entries[1]["has_visual"])
        self.assertTrue(entries[1]["has_audio"])

    # -------------------------------------------------------- no-refmod baseline
    def test_no_refmod_standard_output_unchanged(self):
        base = self._compile_video()
        self.assertTrue(base["ok"], base["conflicts"])
        self.assertNotIn("--refmod", base["cmd"])
        self.assertNotIn("refmods", base["effective"])
        self.assertNotIn("RefMod", base["vram_plan"]["summary"])
        self.assertEqual(base["effective"]["rocm_workflow"], "T2V")
        # Explicit clear/off entries behave like no RefMod at all.
        for cleared in ([], ["none"], ["off"]):
            with self.subTest(cleared=cleared):
                plan = self._compile_video(refmods=cleared)
                self.assertEqual(plan["cmd"], base["cmd"])
                self.assertNotIn("refmods", plan["effective"])
        # Exact argv snapshot for the default text-to-video request.
        expected = [
            str(self.tela), "render",
            "--models", str(self.models_dir),
            "--checkpoint", str(self.models_dir / "diffusion_models" / "fl2va model.safetensors"),
            "--text-encoder", str(self.models_dir / "text_encoders" / "qwen int8.safetensors"),
            "--video-vae", str(self.models_dir / "vae" / "video vae int8.safetensors"),
            "--audio-vae", str(self.models_dir / "vae" / "audio vae fp32.safetensors"),
            "--tokenizer", str(self.tok_dir),
            "--size", "256x256", "--frames", "24", "--audio", "generate",
            "--sampler", "euler", "--steps", "25", "--shift", "6/3",
            "--cfg", "1", "--seed", "12345", "--crf", "16", "--pix-fmt", "yuv420p",
            "--ffmpeg", "/tools with space/ffmpeg",
            "--prompt", "@prompt.txt",
            "--vram-budget", "8gb", "--ram-budget", "24gb",
            "-o", str(self.out_dir / "out.mp4"),
        ]
        self.assertEqual(base["cmd"], expected)
        self.assertNotIn("--refmod", base["cmd"])
        self.assertNotIn("--ref", base["cmd"])
        self.assertNotIn("--first-frame", base["cmd"])
        self.assertNotIn("--latent-upscaler", base["cmd"])
        self.assertNotIn("--upscaler", base["cmd"])


if __name__ == "__main__":
    unittest.main()
