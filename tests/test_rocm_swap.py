"""ROCm Viggle Remake Swap: compiler, worker, queue/UI contracts (offline, no GPU)."""
import copy
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from studio import app as studio
from studio.model_registry import scan_models_directory
from tests._source_helpers import read_frontend_corpus


class RocmSwapTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.role = self.root / "角色素材 目录" / "Dama 完整设定图.png"
        self.extra = self.root / "角色素材 目录" / "Dusk 关键帧参考.png"
        self.guide = self.root / "驱动素材 目录" / "Cara 有声 107帧.mp4"
        self.role.parent.mkdir(parents=True)
        self.guide.parent.mkdir(parents=True)
        self.role.write_bytes(b"png")
        self.extra.write_bytes(b"png")
        self.guide.write_bytes(b"mp4")
        self.models_dir = self.root / "模型 根目录"
        self.models_dir.mkdir(parents=True)
        self.pika_lora = self.models_dir / "loras" / "pika_h3_flex_ref2va_v1_bf16.safetensors"
        self.pika_lora.parent.mkdir(parents=True)
        self.pika_lora.write_bytes(b"pika lora")
        self.tok_dir = self.root / "独立 tokenizer" / "qwen25_tokenizer"
        self.tok_dir.mkdir(parents=True)
        (self.tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
        (self.tok_dir / "merges.txt").write_text("", encoding="utf-8")
        self.tools = {
            "ffmpeg": str(self.root / "工具 目录" / "ffmpeg.exe"),
            "ffprobe": str(self.root / "工具 目录" / "ffprobe.exe"),
        }
        self.cfg = {"models_dir": str(self.models_dir), "text_quant": "auto", "comfyui_fallback": False}
        self.caps = {
            "swap": True,
            "swap_engines": ["viggle_swap"],
            "swap_cli": "remake-swap",
            "swap_attention": ["bf16", "bf16-wmma", "int8", "ck-int8-tiled"],
        }
        self.doc = {
            "backend": "rocm", "hip_device_ok": True, "gpu_count": 1, "gpu_device": 0,
            "gpu_arch": "gfx1100", "vram_total_gb": 16, "tela_version": "0.1.0-rocm",
            "capabilities": self.caps,
        }
        self.source_meta = {
            "probed": True, "has_audio": True, "duration": 107 / 24.0,
            "nb_frames": 107, "width": 736, "height": 1312, "fps": 24.0,
            "rotation": 0, "suggested_aspect": "9:16", "suggested_size": "736x1312",
        }
        self.scan = {
            "available_dit": [
                {"filename": "viggle_remake_swap_pruned_int8_convrot.safetensors",
                 "role": "remake_swap", "precision": "int8", "compatible": True},
                {"filename": "viggle-remake-edit-int4.safetensors",
                 "role": "remake_edit", "precision": "int4", "compatible": True},
                {"filename": "viggle-remake-swap-int4.safetensors",
                 "abs_path": str(self.models_dir / "diffusion_models" / "viggle-remake-swap-int4.safetensors"),
                 "role": "remake_swap", "precision": "int4", "compatible": True},
                {"filename": "minimax-h3-ref2va-int4.safetensors",
                 "abs_path": str(self.models_dir / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors"),
                 "role": "ref2va", "precision": "int4", "compatible": True},
            ],
            "available_text_encoders": [
                {"filename": "qwen3vl_32b_minimax_h3_w4a8.safetensors", "precision": "w4a8"},
                {"filename": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                 "abs_path": str(self.models_dir / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
                 "precision": "int8"},
            ],
            "catalog": [
                {"id": "video_vae_int8", "installed": True,
                 "abs_path": str(self.models_dir / "vae" / "video vae int8.safetensors")},
                {"id": "audio_vae_fp32", "installed": True,
                 "abs_path": str(self.models_dir / "vae" / "audio vae fp32.safetensors")},
            ],
            "qwen_tokenizer_dir": str(self.tok_dir),
            "available_refmods": [],
            "available_loras": [
                {"filename": "pika_h3_flex_ref2va_v1_bf16.safetensors",
                 "abs_path": str(self.pika_lora), "role": "ref2va",
                 "size_gb": 1.96, "from_fallback": False},
            ],
        }
        self.base_req = dict(
            swap_engine="viggle_swap", checkpoint="auto", role_image=str(self.role),
            guide_video=str(self.guide), aspect="auto", mp="0.98", size="auto",
            guide_mp="auto", attn_quant="auto", frames=39, seed=12345,
            role_desc="a woman in a red dress", custom_prompt="", audio_mode="auto",
            lora="none",
        )

    def _doc_all(self, engines=("ref2va", "viggle_swap", "viggle_edit")):
        doc = copy.deepcopy(self.doc)
        doc["capabilities"] = copy.deepcopy(self.caps)
        doc["capabilities"]["swap_engines"] = list(engines)
        return doc

    def tearDown(self):
        self._tmp.cleanup()

    def _find_tool(self, name):
        return self.tools.get(name)

    def _probe(self, path):
        p = Path(path)
        if p == self.guide:
            return dict(self.source_meta)
        return {"probed": False, "has_audio": False}

    def _compile(self, is_preview=True, _compile_kwargs=None, scan=None, doc=None, **kw):
        data = dict(self.base_req)
        data.update(kw)
        req = studio.SwapGenReq(**data)
        with patch.object(studio, "scan_models_directory", return_value=scan or self.scan), \
             patch.object(studio, "find_tool", side_effect=self._find_tool), \
             patch.object(studio, "probe_media_file", side_effect=self._probe):
            return studio.compile_swap_plan(
                req, self.cfg, doc or self.doc, is_preview=is_preview, **(_compile_kwargs or {})
            )

    @staticmethod
    def _ids(plan):
        return {c["id"] for c in plan["conflicts"] if c["severity"] == "error" and c["hard"]}

    def test_base_plan_matches_contract_and_preserves_spaces(self):
        plan = self._compile()
        self.assertTrue(plan["ok"], plan["conflicts"])
        self.assertFalse(plan["has_errors"])
        cmd = plan["cmd"]
        self.assertIn(Path(cmd[0]).name, ("tela", "tela.exe"))
        self.assertEqual(cmd[1], "remake-swap")
        self.assertEqual(cmd[2:4], ["--stage", "check"])
        expected = {
            "--models": str(self.models_dir),
            "--checkpoint": self.scan["available_dit"][2]["abs_path"],
            "--text-encoder": self.scan["available_text_encoders"][1]["abs_path"],
            "--video-vae": self.scan["catalog"][0]["abs_path"],
            "--audio-vae": self.scan["catalog"][1]["abs_path"],
            "--tokenizer": str(self.tok_dir),
            "--guide": str(self.guide),
            "--ref": str(self.role),
            "--size": "736x1312",
            "--frames": "39",
            "--fit": "exact",
            "--seed": "12345",
            "--quant": "attn=ck-int8-tiled",
            "--guide-mp": "0.28",
            "--ffmpeg": self.tools["ffmpeg"],
            "--ffprobe": self.tools["ffprobe"],
            "--prompt": "@prompt.txt",
            "-o": "outputs/swaps/preview.mp4",
        }
        for flag, value in expected.items():
            self.assertIn(flag, cmd)
            self.assertEqual(cmd[cmd.index(flag) + 1], value, flag)
        for forbidden in {
            "--steps", "--sampler", "--cfg", "--shift", "--knots", "--lora", "--audio",
            "--cuda-graph", "--preview", "--vram-budget", "--ram-budget", "--window-frames",
            "--spark", "--ref-tokens", "--crf", "--pix-fmt", "--prompt-neg", "--controlnet",
            "--upscaler", "--latent-upscaler", "--dial", "--pins",
        }:
            self.assertNotIn(forbidden, cmd)
        eff = plan["effective"]
        self.assertEqual(eff["swap_engine"], "viggle_swap")
        self.assertEqual(eff["swap_cli"], "remake-swap")
        self.assertEqual(eff["size"], "736x1312")
        self.assertEqual(eff["frames"], 39)
        self.assertEqual(eff["guide_mp"], "0.28")
        self.assertEqual(eff["attn_quant"], "ck-int8-tiled")
        self.assertEqual(eff["audio_arg"], "forced")
        self.assertEqual(eff["steps"], 0)
        self.assertEqual(eff["cfg"], 1.0)
        self.assertEqual(eff["sampler"], "euler")
        self.assertEqual(eff["rocm_workflow"], "Viggle Remake Swap")
        self.assertIn("39 帧", plan["vram_plan"]["summary"])
        self.assertIn("736x1312", plan["vram_plan"]["summary"])
        self.assertIn("Euler 6 步", plan["vram_plan"]["summary"])
        self.assertIn("CFG 1", plan["vram_plan"]["summary"])
        self.assertIn("guide-mp 0.28", plan["vram_plan"]["summary"])
        # The prompt reuses the existing swap builder/custom entry and keeps audio cues.
        six = studio._rocm_swap_prompt_text(studio.SwapGenReq(**dict(self.base_req, prompt_style="h3_6section")))
        self.assertIn("Audio 1", six)
        self.assertIn("a woman in a red dress", six)

    def test_preview_and_render_commands_are_identical_except_stage(self):
        preview = self._compile(is_preview=True)
        render = self._compile(is_preview=False)
        self.assertTrue(preview["ok"] and render["ok"])
        stage_i = preview["cmd"].index("--stage")
        self.assertEqual(preview["cmd"][stage_i + 1], "check")
        self.assertEqual(render["cmd"][stage_i + 1], "render")
        self.assertEqual(preview["cmd"][:stage_i + 1] + preview["cmd"][stage_i + 2:],
                         render["cmd"][:stage_i + 1] + render["cmd"][stage_i + 2:])
        self.assertEqual(preview["effective"], render["effective"])

    def test_frames_size_attention_and_guide_mp(self):
        # No frames (or 0) derives the delivered count from duration_mode/source.
        self.assertEqual(self._compile(frames=None)["effective"]["frames"], 107)
        self.assertEqual(self._compile(frames=0)["effective"]["frames"], 107)
        # Explicit frame counts stay valid, including legacy 39 and non-grid N.
        self.assertEqual(self._compile(frames=39)["effective"]["frames"], 39)
        self.assertEqual(self._compile(frames=22)["effective"]["frames"], 22)
        self.assertEqual(self._compile(frames=5)["effective"]["frames"], 5)
        non_grid = self._compile(frames=40)
        self.assertTrue(non_grid["ok"], non_grid["conflicts"])
        self.assertEqual(non_grid["effective"]["frames"], 40)
        self.assertEqual(non_grid["effective"]["grid_frames"], 56)
        self.assertEqual(non_grid["cmd"][non_grid["cmd"].index("--frames") + 1], "40")
        self.assertEqual(self._compile(frames=120)["effective"]["grid_frames"], 124)
        # Over engine capacity or source length is rejected explicitly, never truncated.
        over = self._compile(frames=1009)
        self.assertIn("rocm_swap_frames", self._ids(over))
        self.assertFalse(studio._plan_readiness(over, "swap")["ready"])
        self.assertIn("rocm_swap_frames", self._ids(self._compile(frames=1024)))
        source_short = self._compile(frames=120)
        self.assertIn("rocm_swap_guide_duration", self._ids(source_short))
        self.assertFalse(studio._plan_readiness(source_short, "swap")["ready"])
        self.assertEqual(self._compile(frames=None, duration_mode="full")["effective"]["frames"], 107)
        self.assertEqual(self._compile(frames=None, duration_mode="full")["effective"]["grid_frames"], 107)

        self.assertEqual(self._compile(aspect="9:16", mp="0.98")["effective"]["size"], "736x1312")
        self.assertEqual(self._compile(aspect="16:9", mp="0.98")["effective"]["size"], "1312x736")
        custom = self._compile(aspect="custom", size="512x512", guide_mp="0.28")
        self.assertTrue(custom["ok"], custom["conflicts"])
        self.assertEqual(custom["effective"]["size"], "512x512")
        self.assertIn("rocm_swap_size", self._ids(self._compile(aspect="custom", size="bad", guide_mp="0.28")))
        self.assertIn("rocm_swap_guide_mp", self._ids(self._compile(guide_mp="1:1")))
        self.assertIn("rocm_swap_guide_mp", self._ids(self._compile(guide_mp="5.5")))
        self.assertEqual(self._compile(guide_mp="0.46")["cmd"][
            self._compile(guide_mp="0.46")["cmd"].index("--guide-mp") + 1], "0.46")

        for attn in self.caps["swap_attention"]:
            plan = self._compile(attn_quant=attn)
            self.assertTrue(plan["ok"], plan["conflicts"])
            self.assertEqual(plan["effective"]["attn_quant"], attn)
            self.assertIn(f"attn={attn}", plan["cmd"])
        self.assertIn("rocm_swap_attention", self._ids(self._compile(attn_quant="fp8")))
        caps_no_tiled = copy.deepcopy(self.caps)
        caps_no_tiled["swap_attention"] = ["bf16-wmma"]
        doc = copy.deepcopy(self.doc)
        doc["capabilities"] = caps_no_tiled
        auto = self._compile(doc=doc)
        self.assertTrue(auto["ok"], auto["conflicts"])
        self.assertEqual(auto["effective"]["attn_quant"], "bf16-wmma")

    def test_legacy_missing_and_error_configurations_are_rejected_clearly(self):
        # Legacy engine: no swap capability -> old workflow-missing conflict and no queue.
        legacy_doc = copy.deepcopy(self.doc)
        legacy_doc["capabilities"] = {}
        preview = studio._preview_render_plan(
            studio.PreviewCmdReq(task="swap", params=dict(self.base_req)), self.cfg, legacy_doc
        )
        self.assertFalse(preview["readiness"]["ready"])
        self.assertEqual(preview["conflicts"][0]["id"], "rocm_workflow_missing")
        self.assertIn("Viggle Remake Swap", preview["conflicts"][0]["message"])
        with self.assertRaises(studio.HTTPException):
            studio._enqueue_render_batch("swap", studio.SwapGenReq(**self.base_req), self.cfg, legacy_doc, source="mcp")

        def check(change_doc=None, change_scan=None, expected="", **kw):
            doc = copy.deepcopy(self.doc)
            scan = copy.deepcopy(self.scan)
            if change_doc:
                change_doc(doc)
            if change_scan:
                change_scan(scan)
            plan = self._compile(doc=doc, scan=scan, **kw)
            self.assertIn(expected, self._ids(plan), (expected, plan["conflicts"]))
            self.assertFalse(studio._plan_readiness(plan, "swap")["ready"])
            return plan

        check(lambda d: d["capabilities"].pop("swap_cli"), expected="rocm_swap_cli")
        check(lambda d: d["capabilities"].update(swap_engines=[]), expected="rocm_swap_engines")
        check(lambda d: d["capabilities"].update(swap_attention=[]), expected="rocm_swap_attention")
        check(lambda d: d.update(hip_device_ok=False), expected="rocm_device_missing")
        check(lambda d: d.update(gpu_arch="gfx1030"), expected="rocm_swap_device")
        check(lambda d: d.update(gpu_arch=""), expected="rocm_swap_device")
        check(swap_engine="ref2va", expected="rocm_swap_engine")
        check(swap_engine="viggle_edit", expected="rocm_swap_engine")
        check(audio_mode="none", expected="rocm_swap_audio_forced")
        check(audio_mode="generate", expected="rocm_swap_audio_forced")
        check(role_image="", expected="rocm_swap_role")
        check(role_image=str(self.root / "missing.png"), expected="rocm_swap_role")
        check(guide_video=str(self.root / "missing.mp4"), expected="rocm_swap_guide")
        check(lora="some.safetensors", expected="rocm_swap_unsupported")
        check(extra_ref_images=[str(self.role)], expected="rocm_swap_unsupported")
        check(refmods=[{"name": "x"}], expected="rocm_swap_unsupported")
        check(pins="0,2", expected="rocm_swap_unsupported")
        check(blur_mode="head_only", expected="rocm_swap_unsupported")
        check(upscaler="relayvsr", expected="rocm_swap_unsupported")
        check(latent_upscaler="lms_v01", expected="rocm_swap_unsupported")
        check(controlnet="auto", expected="rocm_swap_unsupported")
        check(dials=[{"name": "x"}], expected="rocm_swap_unsupported")
        check(steps=6, expected="rocm_swap_cuda_args")
        check(cfg=2.0, prompt_neg="fog", expected="rocm_swap_cuda_args")
        check(knots="1,0", expected="rocm_swap_cuda_args")
        check(sampler="lcm", expected="rocm_swap_cuda_args")
        check(step_cache="tea", expected="rocm_swap_cuda_args")
        check(spark_mode="on", expected="rocm_swap_cuda_args")
        check(window_mode="manual", expected="rocm_swap_cuda_args")
        check(ref_cache="dna", expected="rocm_swap_cuda_args")
        check(extra_args="--spark on", expected="rocm_swap_extra_args")
        check(checkpoint="viggle_remake_swap_pruned_int8_convrot.safetensors", expected="rocm_swap_checkpoint")
        check(checkpoint="viggle-remake-edit-int4.safetensors", expected="rocm_swap_checkpoint")
        check(lambda d: None, lambda s: s["available_dit"].pop(2), expected="rocm_swap_checkpoint")
        check(text_encoder="qwen3vl_32b_minimax_h3_w4a8.safetensors", expected="rocm_swap_text")
        check(lambda d: None, lambda s: s.update(available_text_encoders=[]), expected="rocm_swap_text")
        check(lambda d: None, lambda s: s.update(catalog=[c for c in s["catalog"] if c["id"] != "video_vae_int8"]), expected="rocm_swap_vae")
        check(lambda d: None, lambda s: s.update(catalog=[c for c in s["catalog"] if c["id"] != "audio_vae_fp32"]), expected="rocm_swap_audio_vae")
        check(lambda d: None, lambda s: s.update(qwen_tokenizer_dir=""), expected="rocm_swap_tokenizer")
        # Guide source checks: no audio, too short, invalid start.
        with patch.dict(os.environ, {"TELA_TOKENIZER": ""}):
            for probe_change, expected in [
                (dict(has_audio=False), "rocm_swap_audio_missing"),
                (dict(duration=20 / 24.0, nb_frames=20), "rocm_swap_guide_duration"),
            ]:
                meta = dict(self.source_meta)
                meta.update(probe_change)
                with patch.object(studio, "scan_models_directory", return_value=self.scan), \
                     patch.object(studio, "find_tool", side_effect=self._find_tool), \
                     patch.object(studio, "probe_media_file", return_value=meta):
                    plan = studio.compile_swap_plan(
                        studio.SwapGenReq(**self.base_req), self.cfg, self.doc, is_preview=True
                    )
                self.assertIn(expected, self._ids(plan), plan["conflicts"])
        with patch.object(studio, "probe_media_file", side_effect=self._probe):
            # Short source (<=5.5s) starts from 0 and ignores a stale start_sec.
            ignored = self._compile(start_sec=4.0)
            self.assertTrue(ignored["ok"], ignored["conflicts"])
            self.assertEqual(ignored["effective"]["start_sec"], 0)
            self.assertTrue(any("忽略起始秒" in line for line in ignored.get("timing_logs", [])))
            self.assertIn("rocm_swap_start", self._ids(self._compile(start_sec=-1)))
        # Missing tools and explicit checkpoint path.
        with patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: self.tools.get(name) if name != "ffprobe" else None), \
             patch.object(studio, "probe_media_file", side_effect=self._probe):
            self.assertIn("rocm_swap_ffprobe", self._ids(studio.compile_swap_plan(
                studio.SwapGenReq(**self.base_req), self.cfg, self.doc, is_preview=True)))
        with patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda name: None if name == "ffmpeg" else self.tools.get(name)), \
             patch.object(studio, "probe_media_file", side_effect=self._probe):
            self.assertIn("rocm_swap_ffmpeg", self._ids(studio.compile_swap_plan(
                studio.SwapGenReq(**self.base_req), self.cfg, self.doc, is_preview=True)))
        explicit = self._compile(checkpoint="viggle-remake-swap-int4.safetensors")
        self.assertTrue(explicit["ok"], explicit["conflicts"])

    def test_rocm_status_readiness_and_tokenizer_discovery(self):
        scan = copy.deepcopy(self.scan)
        studio._rocm_image_status(scan, self.caps, gpu_arch="gfx1100")
        self.assertTrue(scan["ready_for_swap"])
        studio._rocm_image_status(scan, self.caps, gpu_arch="gfx1030")
        self.assertFalse(scan["ready_for_swap"])
        studio._rocm_image_status(scan, self.caps, gpu_arch="")
        self.assertTrue(scan["ready_for_swap"])
        caps = dict(self.caps)
        caps["swap_cli"] = ""
        studio._rocm_image_status(scan, caps, gpu_arch="gfx1100")
        self.assertFalse(scan["ready_for_swap"])
        missing_tok = copy.deepcopy(self.scan)
        missing_tok["qwen_tokenizer_dir"] = ""
        studio._rocm_image_status(missing_tok, self.caps, gpu_arch="gfx1100")
        self.assertFalse(missing_tok["ready_for_swap"])
        # Registry scanner reports the qwen25 tokenizer directory (read-only discovery).
        discovery_models = self.root / "discovery models"
        discovered_tok = discovery_models / "text_encoders" / "qwen25_tokenizer"
        discovered_tok.mkdir(parents=True)
        (discovered_tok / "vocab.json").write_text("{}", encoding="utf-8")
        (discovered_tok / "merges.txt").write_text("", encoding="utf-8")
        reg_scan = scan_models_directory(discovery_models, gpu_cc=0)
        self.assertEqual(Path(reg_scan["qwen_tokenizer_dir"]), discovered_tok)
        empty_root = self.root / "no-models"
        empty_root.mkdir()
        self.assertEqual(scan_models_directory(empty_root, gpu_cc=0)["qwen_tokenizer_dir"], "")

    def _worker_env(self, out_root, env_checks=None, fail_mode="", req_overrides=None,
                    doc=None, scan=None):
        """Run _worker_gen_swap with fake FFmpeg/Tela for ROCm; return (result, calls, state)."""
        outputs = out_root / "outputs"
        cache = out_root / "cache"
        (outputs / "swaps").mkdir(parents=True, exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        prep_meta = dict(self.source_meta, duration=39 / 24.0, nb_frames=39, width=736, height=1312)
        out_meta = dict(self.source_meta, duration=39 / 24.0, nb_frames=39, width=736, height=1312)
        calls = {"ffmpeg": [], "tela": [], "logs": [], "record": [], "prompt_text": None, "guide_path": None}

        def fake_run_cmd(cmd, cwd=None, env=None, capture_tela_hud=False, video_profile=None):
            calls.setdefault("envs", []).append(env)
            if Path(cmd[0]).name.lower() in ("ffmpeg", "ffmpeg.exe"):
                calls["ffmpeg"].append(list(cmd))
                calls["guide_path"] = Path(cmd[-1])
                calls.setdefault("ffmpeg_cwds", []).append(cwd)
                if fail_mode == "ffmpeg_fail":
                    return 1
                Path(cmd[-1]).write_bytes(b"preprocessed")
                return 0
            self.assertEqual(cmd[1], "remake-swap")
            calls["tela"].append(list(cmd))
            calls.setdefault("tela_cwds", []).append(cwd)
            if env_checks:
                env_checks(cmd, env or {}, capture_tela_hud)
            prompt_arg = cmd[cmd.index("--prompt") + 1]
            if prompt_arg.startswith("@"):
                calls["prompt_path"] = Path(prompt_arg[1:])
                calls["prompt_text"] = calls["prompt_path"].read_text(encoding="utf-8")
            out_arg = Path(cmd[cmd.index("-o") + 1])
            if fail_mode == "render_fail":
                return 1
            out_arg.write_bytes(b"rendered mp4")
            return 0

        def probe(path):
            p = Path(path)
            if p == self.guide:
                return dict(self.source_meta)
            if p.name.endswith("_orig_ref.mp4"):
                return dict(prep_meta)
            if p.suffix == ".mp4":
                if fail_mode == "bad_audio":
                    return dict(out_meta, has_audio=False)
                if fail_mode == "bad_frames":
                    return dict(out_meta, nb_frames=38)
                if fail_mode == "bad_size":
                    return dict(out_meta, width=640, height=640)
                return dict(out_meta)
            return {"probed": False, "has_audio": False}

        manager = studio.TaskManager()
        with patch.object(studio, "OUTPUT_DIR", outputs), \
             patch.object(studio, "_safe_tela_io_dir", return_value=cache), \
             patch.object(studio, "TELA_EXE", self.root / "bin 目录" / "tela.exe"), \
             patch.object(studio, "_refresh_doc_if_queued_stale", side_effect=lambda cfg, doc: doc), \
             patch.object(studio, "scan_models_directory", return_value=scan or self.scan), \
             patch.object(studio, "find_tool", side_effect=self._find_tool), \
             patch.object(studio, "probe_media_file", side_effect=probe), \
             patch.object(studio, "TASKS", manager), \
             patch.object(manager, "run_cmd", side_effect=fake_run_cmd), \
             patch.object(manager, "log", side_effect=lambda m, **k: calls["logs"].append(m)), \
             patch.object(studio, "_record_last_run", side_effect=lambda *a, **k: calls["record"].append((a, k))):
            try:
                req_data = dict(
                    self.base_req, custom_prompt="A woman in a red dress walks with a bright smile.",
                    seed=12345,
                )
                if req_overrides:
                    req_data.update(req_overrides)
                req = studio.SwapGenReq(**req_data)
                result = studio._worker_gen_swap(req, self.cfg, doc or self.doc)
                calls["error"] = None
            except Exception as exc:  # noqa: BLE001 - returned to assertions
                result = None
                calls["error"] = exc
        return result, calls

    def test_worker_end_to_end_env_progress_and_output_verification(self):
        def env_checks(cmd, env, capture_tela_hud):
            self.assertTrue(capture_tela_hud)
            for k, v in studio._ROCM_SWAP_ENV.items():
                self.assertEqual(env.get(k), v, k)
            self.assertEqual(env.get("TELA_PREVIEW_PROTO"), "ansi")
            self.assertNotIn("TELA_VIDEO_PROFILE", env)
            self.assertNotIn("TELA_VIDEO_GPU_EVENTS", env)
            self.assertNotIn("TELA_BLOCK_TRACE", env)
            # The guide passed to tela is the preprocessed 39-frame clip, never the 107-frame source.
            self.assertNotEqual(cmd[cmd.index("--guide") + 1], str(self.guide))
            self.assertTrue(cmd[cmd.index("--guide") + 1].endswith("_orig_ref.mp4"))
            self.assertEqual(cmd[cmd.index("--stage") + 1], "render")
            self.assertEqual(cmd[cmd.index("--frames") + 1], "39")
            self.assertEqual(cmd[cmd.index("--size") + 1], "736x1312")
            self.assertEqual(cmd[cmd.index("--seed") + 1], "12345")
            self.assertEqual(cmd[cmd.index("--quant") + 1], "attn=ck-int8-tiled")
            self.assertEqual(cmd[cmd.index("--guide-mp") + 1], "0.28")
            self.assertEqual(cmd[cmd.index("--fit") + 1], "exact")

        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            result, calls = self._worker_env(out_root, env_checks=env_checks)
            self.assertIsNone(calls["error"], calls["error"])
            self.assertEqual(len(calls["ffmpeg"]), 1)
            self.assertEqual(len(calls["tela"]), 1)
            ff = calls["ffmpeg"][0]
            self.assertEqual(ff[ff.index("-i") + 1], str(self.guide))
            self.assertEqual(ff[ff.index("-r") + 1], "24")
            self.assertIn("scale=736:1312:force_original_aspect_ratio=increase,crop=736:1312,setsar=1", ff)
            self.assertNotIn("-frames:v", ff)
            self.assertEqual(ff[ff.index("-t") + 1], "1.624583")
            self.assertEqual(ff[ff.index("-af") + 1], "apad")
            self.assertEqual(ff[ff.index("-ar") + 1], "32000")
            self.assertIn("libx264", ff)
            self.assertIn("aac", ff)
            self.assertEqual(calls["tela_cwds"], [studio.ROOT_DIR])
            self.assertIn("A woman in a red dress walks with a bright smile.", calls["prompt_text"])
            self.assertFalse(calls["prompt_path"].exists(), "prompt temp file should be cleaned after render")
            # Process-wide environment stays clean; only the swap child receives the three overrides.
            for k in studio._ROCM_SWAP_ENV:
                self.assertNotIn(k, os.environ)
                self.assertNotIn(k, studio._tela_runtime_env(self.cfg))
            self.assertEqual(studio._tela_runtime_env(self.cfg).get("TELA_VIDEO_PROFILE"), None)
            self.assertEqual(result["kind"], "swap")
            self.assertEqual(result["frames"], 39)
            self.assertEqual(result["size"], "736x1312")
            self.assertEqual(result["seed"], 12345)
            self.assertTrue(result["rocm_swap"])
            self.assertTrue(result["audio_verified"])
            self.assertFalse(result["identity_verified"])
            self.assertTrue(result["url"].startswith("/outputs/swaps/"))
            self.assertTrue(result["orig_url"].startswith("/outputs/swaps/"))
            out_path = Path(result["path"])
            self.assertTrue(out_path.is_file())
            self.assertTrue(out_path.with_suffix(".meta.json").is_file())
            self.assertTrue(out_path.with_name(out_path.stem + "_orig_ref.mp4").is_file())
            meta = json.loads(out_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["kind"], "swap")
            self.assertEqual(meta["frames"], 39)
            self.assertEqual(meta["grid_frames"], 39)
            self.assertEqual(meta["size"], "736x1312")
            self.assertTrue(meta["rocm_swap"])
            self.assertTrue(meta["audio_verified"])
            self.assertFalse(meta["identity_verified"])
            self.assertEqual(meta["duration_mode"], "preview_5s")
            self.assertEqual(meta["start_sec"], 0.0)
            self.assertTrue(meta["frames_explicit"])
            self.assertEqual(meta["params"]["frames"], 39)
            self.assertIn("A woman in a red dress", meta["prompt"])
            self.assertEqual(len(calls["record"]), 1)

    def test_worker_failures_remove_temp_and_output_files(self):
        for mode, needle in [
            ("ffmpeg_fail", "FFmpeg"),
            ("render_fail", "渲染失败"),
            ("bad_audio", "原声音轨"),
            ("bad_frames", "帧数不符"),
            ("bad_size", "尺寸不符"),
        ]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                result, calls = self._worker_env(Path(tmp), fail_mode=mode)
                self.assertIsNone(result)
                err = calls["error"]
                self.assertIsInstance(err, RuntimeError)
                self.assertIn(needle, str(err))
                swaps = Path(tmp) / "outputs" / "swaps"
                self.assertEqual(list(swaps.glob("*.mp4")), [])
                self.assertEqual(list(swaps.glob("*.meta.json")), [])
                self.assertEqual(list((Path(tmp) / "cache").glob("swap*.txt")), [])
                self.assertEqual(calls["record"], [])

    def test_duration_limits_non_24fps_and_silent_preflight(self):
        def plan_with_meta(meta, **kw):
            with patch.object(studio, "scan_models_directory", return_value=self.scan), \
                 patch.object(studio, "find_tool", side_effect=self._find_tool), \
                 patch.object(studio, "probe_media_file", return_value=meta):
                return studio.compile_swap_plan(
                    studio.SwapGenReq(**{**self.base_req, "frames": None, **kw}), self.cfg, self.doc, is_preview=True
                )

        base_meta = dict(self.source_meta)
        # 30 fps 160-frame source: 5.33s resamples to 128 @24fps (not 160), and preview caps at 124.
        meta30 = dict(base_meta, fps=30.0, nb_frames=160, duration=160 / 30.0)
        full30 = plan_with_meta(meta30, duration_mode="full")
        self.assertTrue(full30["ok"], full30["conflicts"])
        self.assertEqual(full30["effective"]["frames"], 128)
        self.assertEqual(full30["effective"]["grid_frames"], 141)
        prev30 = plan_with_meta(meta30, duration_mode="preview_5s")
        self.assertEqual(prev30["effective"]["frames"], 124)
        self.assertEqual(prev30["effective"]["grid_frames"], 124)
        # Engine grid cap: N=1008 fits, 1009 requires G=1025 and is rejected.
        meta1008 = dict(base_meta, nb_frames=1008, duration=1008 / 24.0)
        ok1008 = plan_with_meta(meta1008, frames=1008)
        self.assertTrue(ok1008["ok"], ok1008["conflicts"])
        self.assertEqual(ok1008["effective"]["grid_frames"], 1008)
        self.assertIn("rocm_swap_frames", self._ids(plan_with_meta(meta1008, frames=1009)))
        # Long full source beyond capacity is rejected, never silently truncated.
        meta_long = dict(base_meta, nb_frames=1100, duration=1100 / 24.0)
        over = plan_with_meta(meta_long, duration_mode="full")
        self.assertIn("rocm_swap_frames", self._ids(over))
        self.assertFalse(studio._plan_readiness(over, "swap")["ready"])
        self.assertEqual(plan_with_meta(meta_long, duration_mode="preview_5s")["effective"]["frames"], 124)
        # Source shorter than the engine minimum or silent is rejected.
        too_short = plan_with_meta(dict(base_meta, nb_frames=3, duration=3 / 24.0))
        self.assertIn("rocm_swap_guide_duration", self._ids(too_short))
        silent = plan_with_meta(dict(base_meta, has_audio=False))
        self.assertIn("rocm_swap_audio_missing", self._ids(silent))
        # Start-second boundary rules on a long source: clamp near the tail; normal start is kept.
        meta12 = dict(base_meta, nb_frames=288, duration=12.0)
        clamped = plan_with_meta(meta12, start_sec=10.0)
        self.assertTrue(clamped["ok"], clamped["conflicts"])
        self.assertEqual(clamped["effective"]["start_sec"], 6.8)
        self.assertEqual(clamped["effective"]["frames"], 124)
        normal = plan_with_meta(meta12, start_sec=2.0)
        self.assertEqual(normal["effective"]["start_sec"], 2.0)
        self.assertEqual(normal["effective"]["frames"], 124)

    @staticmethod
    def _media_tool(name):
        found = shutil.which(name)
        if found:
            return found
        home = Path.home() / ".local/state/tela-rocm-rust/studio-media-tools/node_modules"
        pkg = "@ffmpeg-installer/linux-x64" if name == "ffmpeg" else "@ffprobe-installer/linux-x64"
        cand = home / pkg / name
        return str(cand) if cand.is_file() else ""

    def _real_probe(self, path):
        ffprobe = self._media_tool("ffprobe")
        out = subprocess.run(
            [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True,
        )
        data = json.loads(out.stdout or "{}")
        streams = data.get("streams", [])
        v = next((s for s in streams if s.get("codec_type") == "video"), {})
        a = next((s for s in streams if s.get("codec_type") == "audio"), {})
        cnt = subprocess.run(
            [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True,
        )
        try:
            frames = int((cnt.stdout or "0").strip().splitlines()[0])
        except (ValueError, IndexError):
            frames = int(v.get("nb_frames") or 0)
        return {
            "frames": frames,
            "width": int(v.get("width") or 0),
            "height": int(v.get("height") or 0),
            "has_audio": bool(a),
            "audio_duration": float(a.get("duration") or 0.0),
            "sample_rate": str(a.get("sample_rate") or ""),
            "duration": float((data.get("format") or {}).get("duration") or 0.0),
        }

    def _make_source(self, path, *, fps=24, frames=124, audio_rate=44100, audio_duration=None,
                     has_audio=True, width=320, height=240):
        ffmpeg = self._media_tool("ffmpeg")
        dur = frames / float(fps)
        adur = dur if audio_duration is None else float(audio_duration)
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc=size={width}x{height}:rate={fps}:duration={dur:.6f}",
        ]
        if has_audio:
            cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={audio_rate}:duration={adur:.6f}"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-t", f"{dur:.6f}"]
        cmd += ["-c:a", "aac", "-ar", str(audio_rate)] if has_audio else ["-an"]
        cmd += [str(path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        meta = self._real_probe(path)
        self.assertEqual(meta["frames"], frames, (path, meta))
        self.assertEqual(meta["has_audio"], has_audio, (path, meta))
        return meta

    def _run_real_worker(self, source_path, doc=None, **req_overrides):
        ffmpeg, ffprobe = self._media_tool("ffmpeg"), self._media_tool("ffprobe")
        if not ffmpeg or not ffprobe:
            self.skipTest("real ffmpeg/ffprobe not available")
        root = Path(tempfile.mkdtemp(prefix="rocm-swap-real-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        outputs = root / "outputs"
        (outputs / "swaps").mkdir(parents=True)
        cache = root / "cache"
        cache.mkdir()
        role = root / "role.png"
        role.write_bytes(b"\x89PNG\r\n\x1a\n")
        capture = {
            "argv": None, "cwd": None, "guide_path": None, "guide_frames": None,
            "guide_audio": None, "engine_calls": 0, "ffmpeg_cmds": [], "logs": [],
        }

        def find_tool(name):
            if name == "ffmpeg":
                return ffmpeg
            if name == "ffprobe":
                return ffprobe
            return self._find_tool(name)

        manager = studio.TaskManager()

        def fake_run_cmd(cmd, cwd=None, env=None, capture_tela_hud=False, video_profile=None):
            if Path(cmd[0]).name.lower() in ("ffmpeg", "ffmpeg.exe"):
                capture["ffmpeg_cmds"].append(list(cmd))
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    capture["logs"].append(proc.stderr or "")
                return proc.returncode
            capture["engine_calls"] += 1
            capture["argv"] = list(cmd)
            capture["cwd"] = cwd
            guide = Path(cmd[cmd.index("--guide") + 1])
            capture["guide_path"] = str(guide)
            gm = self._real_probe(guide)
            capture["guide_frames"] = gm["frames"]
            capture["guide_audio"] = gm["audio_duration"]
            n = int(cmd[cmd.index("--frames") + 1])
            out = Path(cmd[cmd.index("-o") + 1])
            cap = (n - 0.01) / 24.0
            proc = subprocess.run([
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(guide),
                "-t", f"{cap:.6f}", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                "-af", "apad", "-c:a", "aac", "-b:a", "192k", "-ar", "32000", str(out),
            ], capture_output=True, text=True)
            return proc.returncode

        data = dict(self.base_req)
        data.pop("frames", None)
        data.update({"role_image": str(role), "guide_video": str(source_path)})
        data.update(req_overrides)
        req = studio.SwapGenReq(**data)
        with patch.object(studio, "OUTPUT_DIR", outputs), \
             patch.object(studio, "TELA_EXE", root / "bin" / "tela"), \
             patch.object(studio, "_safe_tela_io_dir", return_value=cache), \
             patch.object(studio, "_refresh_doc_if_queued_stale", side_effect=lambda cfg, doc: doc), \
             patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=find_tool), \
             patch.object(studio, "TASKS", manager), \
             patch.object(manager, "run_cmd", side_effect=fake_run_cmd), \
             patch.object(manager, "log", side_effect=lambda m, **k: capture["logs"].append(m)), \
             patch.object(studio, "_record_last_run", side_effect=lambda *a, **k: None):
            result = studio._worker_gen_swap(req, self.cfg, doc or self.doc)
        return result, capture, outputs

    def test_real_ffmpeg_preprocessing_frame_grid_audio_and_cwd(self):
        if not self._media_tool("ffmpeg") or not self._media_tool("ffprobe"):
            self.skipTest("real ffmpeg/ffprobe not available")
        root = Path(tempfile.mkdtemp(prefix="rocm-swap-media-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)

        def check_case(name, source, expected_n, expected_g, expected_start=0.0, **overrides):
            with self.subTest(case=name):
                res, cap, outputs = self._run_real_worker(source, **overrides)
                self.assertEqual(cap["engine_calls"], 1)
                self.assertEqual(cap["cwd"], studio.ROOT_DIR)
                argv = cap["argv"]
                self.assertEqual(argv[argv.index("--frames") + 1], str(expected_n))
                self.assertEqual(argv[argv.index("--fit") + 1], "exact")
                self.assertEqual(cap["guide_frames"], expected_g)
                self.assertEqual(res["frames"], expected_n)
                self.assertEqual(res["grid_frames"], expected_g)
                self.assertEqual(res["duration"], round(expected_n / 24.0, 2))
                meta = json.loads(Path(res["path"]).with_suffix(".meta.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["frames"], expected_n)
                self.assertEqual(meta["grid_frames"], expected_g)
                self.assertEqual(meta["duration_mode"], overrides.get("duration_mode", "preview_5s"))
                self.assertAlmostEqual(meta["start_sec"], expected_start, places=2)
                self.assertEqual(meta["params"]["frames"], overrides.get("frames"))
                self.assertEqual(meta["frames_explicit"], overrides.get("frames") is not None)
                out_path = Path(res["path"])
                orig_ref = out_path.with_name(out_path.stem + "_orig_ref.mp4")
                self.assertTrue(orig_ref.is_file())
                om = self._real_probe(orig_ref)
                self.assertEqual(om["frames"], expected_n)
                self.assertTrue(om["has_audio"])
                self.assertLessEqual(abs(om["audio_duration"] - expected_n / 24.0), 0.01,
                                     (om, expected_n / 24.0))
                self.assertEqual(om["sample_rate"], "32000")
                # The engine receives the original N-frame clip when no grid padding is needed;
                # otherwise it receives a separate temporary G-frame guide.
                if expected_g == expected_n:
                    self.assertEqual(Path(cap["guide_path"]), orig_ref)
                else:
                    self.assertNotEqual(Path(cap["guide_path"]), orig_ref)
                    self.assertLessEqual(abs(cap["guide_audio"] - expected_g / 24.0), 0.01)
                for cmd in cap["ffmpeg_cmds"]:
                    self.assertNotIn("-frames:v", cmd)
                    self.assertEqual(cmd[cmd.index("-af") + 1], "apad")
                    self.assertEqual(cmd[cmd.index("-ar") + 1], "32000")
                    self.assertIn("-t", cmd)
                    self.assertIn("libx264", cmd)
                return res, cap, outputs

        src124 = root / "src_124f_44k.mp4"
        self._make_source(src124, frames=124, audio_rate=44100)
        res124, cap124, _ = check_case("124->124 sync", src124, 124, 124)
        self.assertAlmostEqual(self._real_probe(Path(res124["path"]).with_name(
            Path(res124["path"]).stem + "_orig_ref.mp4"))["audio_duration"], 124 / 24.0, delta=0.01)
        self.assertIn("5.166250", cap124["ffmpeg_cmds"][0])

        src107 = root / "src_107f.mp4"
        self._make_source(src107, frames=107)
        check_case("107->107", src107, 107, 107)
        res_ignored, cap_ignored, _ = check_case(
            "short source ignores start", src107, 107, 107, start_sec=4.0)
        self.assertTrue(any("忽略起始秒" in line for line in cap_ignored["logs"]))

        src120 = root / "src_120f.mp4"
        self._make_source(src120, frames=120)
        _, cap120, _ = check_case("120->120 internal 124", src120, 120, 124)
        self.assertEqual(len(cap120["ffmpeg_cmds"]), 2)
        self.assertIn("tpad=stop_mode=clone:stop=4", " ".join(cap120["ffmpeg_cmds"][1]))

        # Legacy API explicitly passing frames=39 still delivers 39.
        _, cap39, _ = check_case("explicit legacy 39", src124, 39, 39, frames=39)
        self.assertEqual(cap39["argv"][cap39["argv"].index("--frames") + 1], "39")

        src30 = root / "src_30fps_150f.mp4"
        self._make_source(src30, fps=30, frames=150)
        check_case("30fps 150f -> 120f @24fps", src30, 120, 124)

        src30b = root / "src_30fps_160f.mp4"
        self._make_source(src30b, fps=30, frames=160)
        check_case("30fps 160f 5.33s preview cap 124", src30b, 124, 124)

        # 44.1k AAC source with a short audio track is padded to the video duration.
        src_short_audio = root / "src_short_audio.mp4"
        self._make_source(src_short_audio, frames=124, audio_rate=44100, audio_duration=2.0)
        self.assertLess(self._real_probe(src_short_audio)["audio_duration"], 2.5)
        check_case("short audio padded", src_short_audio, 124, 124)

        # 44.1k source whose decoded audio ends just before the last video frame
        # (AAC tail packet gap) is still padded to the exact delivered duration.
        src_tail_audio = root / "src_44k_tail_gap.mp4"
        self._make_source(src_tail_audio, frames=124, audio_rate=44100,
                          audio_duration=124 / 24.0 - 0.06)
        check_case("44.1k tail audio padded", src_tail_audio, 124, 124)

        # Silent synthetic source: real ffprobe reports no audio and the formal
        # Studio worker rejects it before any engine render.
        src_silent = root / "src_silent_107f.mp4"
        silent_meta = self._make_source(src_silent, frames=107, has_audio=False)
        self.assertFalse(silent_meta["has_audio"])
        with self.assertRaises(RuntimeError) as cm:
            self._run_real_worker(src_silent)
        self.assertIn("包含音轨", str(cm.exception))

        # Long source: preview caps at 124, full takes the whole source, start clamps near tail.
        src_long = root / "src_long_12s.mp4"
        self._make_source(src_long, frames=288)
        check_case("long preview", src_long, 124, 124)
        check_case("long preview start 2s", src_long, 124, 124, expected_start=2.0, start_sec=2.0)
        _, cap_clamp, _ = check_case(
            "long preview tail clamp", src_long, 124, 124, expected_start=6.8, start_sec=10.0)
        self.assertIn("6.800", cap_clamp["ffmpeg_cmds"][0])
        check_case("long full", src_long, 288, 294, duration_mode="full")
        self.assertEqual(self._real_probe(src_long)["frames"], 288)

    def test_real_ffmpeg_preprocessing_ref2va_and_viggle_edit_routes(self):
        if not self._media_tool("ffmpeg") or not self._media_tool("ffprobe"):
            self.skipTest("real ffmpeg/ffprobe not available")
        root = Path(tempfile.mkdtemp(prefix="rocm-swap-route-media-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        src124 = root / "src_124f_44k.mp4"
        self._make_source(src124, frames=124, audio_rate=44100)
        doc_all = self._doc_all()

        res_ref, cap_ref, _ = self._run_real_worker(
            src124, doc=doc_all, swap_engine="ref2va",
            role_desc="a woman in a blue coat", custom_prompt="",
        )
        argv_ref = cap_ref["argv"]
        self.assertEqual(argv_ref[argv_ref.index("--swap-engine") + 1], "ref2va")
        self.assertEqual(argv_ref[argv_ref.index("--lora") + 1], str(self.pika_lora))
        self.assertNotIn("--fit", argv_ref)
        self.assertNotIn("--pins", argv_ref)
        self.assertNotIn("--keyframe-until", argv_ref)
        self.assertEqual(argv_ref[argv_ref.index("--frames") + 1], "124")
        self.assertEqual(cap_ref["cwd"], studio.ROOT_DIR)
        self.assertEqual(cap_ref["guide_frames"], 124)
        self.assertEqual(res_ref["frames"], 124)
        self.assertEqual(res_ref["grid_frames"], 124)
        self.assertEqual(res_ref["swap_engine"], "ref2va")
        self.assertEqual(res_ref["lora"], "pika_h3_flex_ref2va_v1_bf16.safetensors")
        out_ref = Path(res_ref["path"])
        orig_ref = out_ref.with_name(out_ref.stem + "_orig_ref.mp4")
        om_ref = self._real_probe(orig_ref)
        self.assertEqual(om_ref["frames"], 124)
        self.assertTrue(om_ref["has_audio"])
        self.assertLessEqual(abs(om_ref["audio_duration"] - 124 / 24.0), 0.01)
        meta_ref = json.loads(out_ref.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta_ref["swap_engine"], "ref2va")
        self.assertEqual(meta_ref["lora"], "pika_h3_flex_ref2va_v1_bf16.safetensors")
        self.assertEqual(meta_ref["frames"], 124)

        res_edit, cap_edit, _ = self._run_real_worker(
            src124, doc=doc_all, swap_engine="viggle_edit",
            role_desc="", custom_prompt="Remove the wind turbine while keeping the sky.",
            pins="123",
        )
        argv_edit = cap_edit["argv"]
        self.assertEqual(argv_edit[argv_edit.index("--swap-engine") + 1], "viggle_edit")
        self.assertEqual(argv_edit[argv_edit.index("--fit") + 1], "exact")
        self.assertEqual(argv_edit[argv_edit.index("--pins") + 1], "123")
        self.assertNotIn("--lora", argv_edit)
        self.assertEqual(argv_edit[argv_edit.index("--frames") + 1], "124")
        self.assertEqual(cap_edit["cwd"], studio.ROOT_DIR)
        self.assertEqual(cap_edit["guide_frames"], 124)
        self.assertEqual(res_edit["frames"], 124)
        self.assertEqual(res_edit["pins"], "123")
        self.assertEqual(res_edit["swap_engine"], "viggle_edit")
        out_edit = Path(res_edit["path"])
        orig_edit = out_edit.with_name(out_edit.stem + "_orig_ref.mp4")
        om_edit = self._real_probe(orig_edit)
        self.assertEqual(om_edit["frames"], 124)
        self.assertTrue(om_edit["has_audio"])
        self.assertLessEqual(abs(om_edit["audio_duration"] - 124 / 24.0), 0.01)
        meta_edit = json.loads(out_edit.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta_edit["swap_engine"], "viggle_edit")
        self.assertEqual(meta_edit["pins"], "123")
        self.assertEqual(meta_edit["frames"], 124)

        # Pins outside the actual effective 124-frame clip are rejected before render.
        with self.assertRaises(RuntimeError) as cm:
            self._run_real_worker(
                src124, doc=doc_all, swap_engine="viggle_edit",
                role_desc="", custom_prompt="Remove the wind turbine.", pins="124",
            )
        self.assertIn("超出当前输出帧数", str(cm.exception))

    def test_progress_milestones_include_swap_and_block(self):
        self.assertEqual(studio._HUD_MILESTONE_RE.search("Swap 1/6 预加载").group(1), "Swap 1/6")
        self.assertEqual(studio._HUD_MILESTONE_RE.search("block 10/50").group(1), "block 10/50")
        manager = studio.TaskManager()
        logs = []
        with patch.object(manager, "log", side_effect=lambda m, **k: logs.append(m)):
            manager.update_hud(["Swap 1/6 loading model"])
            self.assertIn("Swap 1/6", manager.progress_text)
            manager.update_hud(["Swap 1/6 loading model"])
            self.assertEqual(sum("Swap 1/6" in x for x in logs), 1)
            manager.update_hud(["block 10/50"])
            self.assertIn("block 10/50", manager.progress_text)
            manager.update_hud(["block 10/50"])
            self.assertEqual(sum("block 10/50" in x for x in logs), 1)

    def test_queue_marks_done_failed_and_canceled_for_swap(self):
        manager = studio.TaskManager()
        result = {
            "kind": "swap", "url": "/outputs/swaps/a.mp4", "orig_url": "/outputs/swaps/a_orig_ref.mp4",
            "frames": 39, "size": "736x1312", "rocm_swap": True, "identity_verified": False,
        }
        with patch.object(manager, "_begin_task_runtime"), patch.object(manager, "log"), \
             patch.object(studio.IMAGE_SESSION, "release"):
            done = manager.run_queued_render({"kind": "swap", "title": "Viggle 换人", "_fn": lambda: result})
            self.assertEqual(done["status"], "done")
            self.assertEqual(done["result"]["url"], result["url"])
            self.assertEqual(done["result"]["orig_url"], result["orig_url"])
            self.assertFalse(done["error"])
        manager = studio.TaskManager()
        with patch.object(manager, "_begin_task_runtime"), patch.object(manager, "log"), \
             patch.object(studio.IMAGE_SESSION, "release"):
            failed = manager.run_queued_render({
                "kind": "swap", "title": "Viggle 换人",
                "_fn": lambda: (_ for _ in ()).throw(RuntimeError("ROCm 换人渲染失败：boom")),
            })
            self.assertEqual(failed["status"], "failed")
            self.assertIn("boom", failed["error"])
            self.assertIn("已中止", failed["progress_text"])
        manager = studio.TaskManager()
        manager.cancel_flag = True
        with patch.object(manager, "_begin_task_runtime"), patch.object(manager, "log"), \
             patch.object(studio.IMAGE_SESSION, "release"):
            canceled = manager.run_queued_render({
                "kind": "swap", "title": "Viggle 换人",
                "_fn": lambda: (_ for _ in ()).throw(RuntimeError("任务已取消")),
            })
            self.assertEqual(canceled["status"], "canceled")
            self.assertEqual(canceled["error"], "任务已手动取消")

    def test_video_hud_v1_gates_render_preview_and_maps_linear_modes(self):
        # Legacy engines (no video_hud_v1) never receive --preview on any stage
        # regardless of the shared preview_mode setting.
        for mode in ("auto", "linear", "taeh3_12", "taeh3_24", "off"):
            self.cfg["preview_mode"] = mode
            doc_old = self._doc_all()
            for is_preview in (True, False):
                plan = self._compile(is_preview=is_preview, doc=doc_old)
                self.assertTrue(plan["ok"], plan["conflicts"])
                self.assertNotIn("--preview", plan["cmd"], (mode, is_preview))
                self.assertEqual(plan["effective"]["preview"], "")
        # New engines declare video_hud_v1: check never receives --preview;
        # render receives on/off for every route and every shared setting.
        for engine in ("ref2va", "viggle_swap", "viggle_edit"):
            for mode, expected in (("auto", "on"), ("linear", "on"),
                                   ("taeh3_12", "on"), ("taeh3_24", "on"), ("off", "off")):
                self.cfg["preview_mode"] = mode
                doc_new = self._doc_all()
                doc_new["capabilities"]["video_hud_v1"] = True
                with self.subTest(engine=engine, mode=mode):
                    check = self._compile(is_preview=True, doc=doc_new)
                    render = self._compile(is_preview=False, doc=doc_new)
                    self.assertTrue(check["ok"] and render["ok"], (check["conflicts"], render["conflicts"]))
                    self.assertNotIn("--preview", check["cmd"])
                    self.assertEqual(check["cmd"][check["cmd"].index("--stage") + 1], "check")
                    self.assertEqual(render["cmd"][render["cmd"].index("--stage") + 1], "render")
                    self.assertEqual(render["cmd"].count("--preview"), 1)
                    self.assertEqual(render["cmd"][render["cmd"].index("--preview") + 1], expected)
                    self.assertEqual(check["effective"], render["effective"])
                    self.assertEqual(render["effective"]["preview"], expected)
                    self.assertFalse(any("taeh3" in str(x).lower() or ":fps=" in str(x)
                                         for x in check["cmd"] + render["cmd"]))
                    # Only stage and preview differ between check and render.
                    def strip(cmd):
                        out = list(cmd)
                        i = out.index("--stage")
                        del out[i + 1]
                        if "--preview" in out:
                            j = out.index("--preview")
                            del out[j:j + 2]
                        return out
                    self.assertEqual(strip(check["cmd"]), strip(render["cmd"]))
        # False/non-true declarations stay conservative.
        for bogus in (False, None, 0, 1, "true"):
            doc_bogus = self._doc_all()
            doc_bogus["capabilities"]["video_hud_v1"] = bogus
            render = self._compile(is_preview=False, doc=doc_bogus)
            self.assertNotIn("--preview", render["cmd"], bogus)

    def test_ref2va_and_viggle_edit_commands_and_readiness(self):
        doc_all = self._doc_all()

        # Ref2VA classic swap: explicit --swap-engine, Pika Flex 6-step LCM LoRA,
        # multiple ordered --ref, no --fit/--pins/--keyframe-until.
        ref = self._compile(doc=doc_all, swap_engine="ref2va",
                            extra_ref_images=[str(self.extra)], role_desc="a woman in a blue coat")
        self.assertTrue(ref["ok"], ref["conflicts"])
        cmd = ref["cmd"]
        self.assertEqual(cmd[1], "remake-swap")
        self.assertEqual(cmd[cmd.index("--swap-engine") + 1], "ref2va")
        self.assertEqual(cmd[cmd.index("--lora") + 1], str(self.pika_lora))
        self.assertTrue(Path(cmd[cmd.index("--lora") + 1]).is_file())
        refs = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--ref"]
        self.assertEqual(refs, [str(self.role), str(self.extra)])
        for flag in ("--fit", "--pins", "--keyframe-until"):
            self.assertNotIn(flag, cmd)
        for flag in ("--steps", "--cfg", "--sampler", "--knots", "--shift"):
            self.assertNotIn(flag, cmd)
        eff = ref["effective"]
        self.assertEqual(eff["swap_engine"], "ref2va")
        self.assertEqual(eff["swap_cli"], "remake-swap")
        self.assertEqual(eff["rocm_workflow"], "Ref2VA Classic Swap")
        self.assertEqual(eff["lora"], "pika_h3_flex_ref2va_v1_bf16.safetensors")
        self.assertEqual(eff["lora_family"], "pika")
        self.assertEqual(eff["lora_path"], str(self.pika_lora))
        self.assertEqual(eff["sampler"], "lcm")
        self.assertEqual(eff["steps"], 6)
        self.assertEqual(eff["cfg"], 1.0)
        self.assertEqual(eff["ref_images"], [str(self.role), str(self.extra)])
        self.assertIn("Ref2VA 经典换人", ref["vram_plan"]["summary"])
        self.assertIn("Pika Flex 6 步 LCM", ref["vram_plan"]["summary"])
        self.assertNotIn("Euler 6 步", ref["vram_plan"]["summary"])
        self.assertNotIn("25 步", ref["vram_plan"]["summary"])

        # Viggle Edit: explicit --swap-engine, --fit exact, keyframe --pins one entry per reference image.
        edit = self._compile(doc=doc_all, swap_engine="viggle_edit",
                             extra_ref_images=[str(self.extra)],
                             custom_prompt="Remove the wind turbine, keep the sky and camera motion.",
                             pins="0,none")
        self.assertTrue(edit["ok"], edit["conflicts"])
        ecmd = edit["cmd"]
        self.assertEqual(ecmd[ecmd.index("--swap-engine") + 1], "viggle_edit")
        self.assertEqual(ecmd[ecmd.index("--pins") + 1], "0,none")
        self.assertEqual(ecmd[ecmd.index("--fit") + 1], "exact")
        self.assertNotIn("--lora", ecmd)
        self.assertEqual([ecmd[i + 1] for i, x in enumerate(ecmd) if x == "--ref"],
                         [str(self.role), str(self.extra)])
        self.assertNotIn("--keyframe-until", ecmd)
        eeff = edit["effective"]
        self.assertEqual(eeff["swap_engine"], "viggle_edit")
        self.assertEqual(eeff["rocm_workflow"], "Viggle Remake Edit")
        self.assertEqual(eeff["pins"], "0,none")
        self.assertEqual(eeff["sampler"], "")
        self.assertIn("Viggle Remake Edit", edit["vram_plan"]["summary"])
        self.assertIn("引擎默认调度", edit["vram_plan"]["summary"])
        self.assertIn("pins 0,none", edit["vram_plan"]["summary"])
        self.assertNotIn("Euler 6 步", edit["vram_plan"]["summary"])

        # Preview and render commands stay identical except --stage on both new routes.
        for route_kw in (
            dict(swap_engine="ref2va", extra_ref_images=[str(self.extra)]),
            dict(swap_engine="viggle_edit", extra_ref_images=[str(self.extra)],
                 custom_prompt="Remove the wind turbine.", pins="0,none"),
        ):
            preview = self._compile(doc=doc_all, is_preview=True, **route_kw)
            render = self._compile(doc=doc_all, is_preview=False, **route_kw)
            self.assertTrue(preview["ok"] and render["ok"], (preview["conflicts"], render["conflicts"]))
            stage_i = preview["cmd"].index("--stage")
            self.assertEqual(preview["cmd"][stage_i + 1], "check")
            self.assertEqual(render["cmd"][stage_i + 1], "render")
            self.assertEqual(preview["cmd"][:stage_i + 1] + preview["cmd"][stage_i + 2:],
                             render["cmd"][:stage_i + 1] + render["cmd"][stage_i + 2:])
            self.assertEqual(preview["effective"], render["effective"])

        # Edit pin errors and conservative override rejection.
        def edit_ids(**kw):
            return self._ids(self._compile(doc=doc_all, swap_engine="viggle_edit",
                                           custom_prompt="Edit the scene.",
                                           extra_ref_images=[str(self.extra)], **kw))
        self.assertIn("pins_out_of_range", edit_ids(pins="0,39"))
        self.assertIn("pins_count_mismatch", edit_ids(pins="0"))
        self.assertIn("pins_all_none", edit_ids(pins="none,none"))
        self.assertIn("invalid_pins", edit_ids(pins="0,oops"))
        self.assertIn("rocm_swap_keyframe_until", edit_ids(pins="0,1", keyframe_until=0.5))
        self.assertIn("rocm_swap_keyframe_until", self._ids(self._compile(
            doc=doc_all, swap_engine="ref2va", keyframe_until=0.5)))
        self.assertIn("rocm_swap_keyframe_until", self._ids(self._compile(
            doc=doc_all, swap_engine="viggle_swap", keyframe_until=0.5)))
        self.assertIn("rocm_swap_prompt", self._ids(self._compile(
            doc=doc_all, swap_engine="viggle_edit", custom_prompt="", role_desc="")))
        self.assertIn("rocm_swap_prompt", self._ids(self._compile(
            doc=doc_all, swap_engine="viggle_edit", custom_prompt="",
            role_desc="stale character description must not become edit instructions")))
        # Reference count bounds: Ref2VA accepts 1..9 total --ref, Viggle Edit 1..16.
        self.assertTrue(self._compile(
            doc=doc_all, swap_engine="ref2va", role_desc="a woman",
            extra_ref_images=[str(self.extra)] * 8)["ok"])
        self.assertIn("rocm_swap_ref", self._ids(self._compile(
            doc=doc_all, swap_engine="ref2va", role_desc="a woman",
            extra_ref_images=[str(self.extra)] * 9)))
        edit_base = dict(doc=doc_all, swap_engine="viggle_edit", custom_prompt="Edit the scene.")
        self.assertTrue(self._compile(extra_ref_images=[str(self.extra)] * 15, **edit_base)["ok"])
        self.assertIn("rocm_swap_ref", self._ids(self._compile(
            extra_ref_images=[str(self.extra)] * 16, **edit_base)))
        # Unknown/undeclared engine never silently falls back to Swap.
        self.assertIn("rocm_swap_engine", self._ids(self._compile(
            doc=doc_all, swap_engine="other")))
        only_swap = self._doc_all(("viggle_swap",))
        self.assertIn("rocm_swap_engine", self._ids(self._compile(
            doc=only_swap, swap_engine="ref2va")))
        self.assertIn("rocm_swap_engine", self._ids(self._compile(
            doc=only_swap, swap_engine="viggle_edit")))

        # Per-engine readiness tracks each mode's own INT4 checkpoint and doctor declaration.
        scan_all = copy.deepcopy(self.scan)
        studio._rocm_image_status(scan_all, doc_all["capabilities"], gpu_arch="gfx1100")
        self.assertEqual(scan_all["swap_declared_engines"], ["ref2va", "viggle_swap", "viggle_edit"])
        self.assertEqual(scan_all["swap_ready_engines"], ["ref2va", "viggle_swap", "viggle_edit"])
        self.assertTrue(scan_all["ready_for_swap"])
        self.assertTrue(all(scan_all["swap_engine_status"][e]["ready"] for e in studio.ROCM_SWAP_ENGINE_ORDER))
        no_edit = copy.deepcopy(self.scan)
        no_edit["available_dit"] = [d for d in no_edit["available_dit"] if d["role"] != "remake_edit"]
        studio._rocm_image_status(no_edit, doc_all["capabilities"], gpu_arch="gfx1100")
        self.assertEqual(no_edit["swap_ready_engines"], ["ref2va", "viggle_swap"])
        self.assertFalse(no_edit["swap_engine_status"]["viggle_edit"]["ready"])
        self.assertIn("checkpoint:viggle-remake-edit-int4.safetensors",
                      no_edit["swap_engine_status"]["viggle_edit"]["missing"])
        compiled_missing = self._compile(doc=doc_all, scan=no_edit, swap_engine="viggle_edit",
                                         custom_prompt="Edit the scene.")
        self.assertIn("rocm_swap_checkpoint", self._ids(compiled_missing))
        # Ref2VA requires its own Pika Flex 6-step LCM adapter; missing weight is
        # not ready and never falls back to a 25-step schedule.
        # Ref2VA swap must reject the legacy v1.3 filename alias at the real
        # engine boundary (auto discovery, readiness and explicit selection),
        # while the catalog keeps that alias for ordinary video resolution.
        v13_scan = copy.deepcopy(self.scan)
        v13_name = "minimax-h3-ref2va-v1.3-int4.safetensors"
        for dit in v13_scan["available_dit"]:
            if dit.get("filename") == "minimax-h3-ref2va-int4.safetensors":
                dit["filename"] = v13_name
                dit["abs_path"] = str(self.models_dir / "diffusion_models" / v13_name)
        studio._rocm_image_status(v13_scan, doc_all["capabilities"], gpu_arch="gfx1100")
        self.assertFalse(v13_scan["swap_engine_status"]["ref2va"]["ready"])
        self.assertIn("checkpoint:minimax-h3-ref2va-int4.safetensors",
                      v13_scan["swap_engine_status"]["ref2va"]["missing"])
        self.assertNotIn("ref2va", v13_scan["swap_ready_engines"])
        auto_v13 = self._compile(doc=doc_all, scan=v13_scan, swap_engine="ref2va",
                                 role_desc="a woman")
        self.assertIn("rocm_swap_checkpoint", self._ids(auto_v13))
        explicit_v13 = self._compile(doc=doc_all, swap_engine="ref2va",
                                     role_desc="a woman", checkpoint=v13_name)
        self.assertIn("rocm_swap_checkpoint", self._ids(explicit_v13))
        self.assertIn(v13_name, next(m for m in studio.MODEL_CATALOG if m["id"] == "dit_ref2va_int4")["alt_filenames"])
        no_pika = copy.deepcopy(self.scan)
        no_pika["available_loras"] = []
        studio._rocm_image_status(no_pika, doc_all["capabilities"], gpu_arch="gfx1100")
        self.assertEqual(no_pika["swap_ready_engines"], ["viggle_swap", "viggle_edit"])
        self.assertFalse(no_pika["swap_engine_status"]["ref2va"]["ready"])
        self.assertIn("lora:pika_h3_flex_ref2va_v1_bf16.safetensors",
                      no_pika["swap_engine_status"]["ref2va"]["missing"])
        only_ref_doc = self._doc_all(("ref2va",))
        only_ref_scan = copy.deepcopy(no_pika)
        studio._rocm_image_status(only_ref_scan, only_ref_doc["capabilities"], gpu_arch="gfx1100")
        self.assertEqual(only_ref_scan["swap_ready_engines"], [])
        self.assertFalse(only_ref_scan["ready_for_swap"])
        compiled_no_pika = self._compile(
            doc=doc_all, scan=no_pika, swap_engine="ref2va", role_desc="a woman")
        self.assertIn("rocm_swap_lora", self._ids(compiled_no_pika))
        self.assertFalse(studio._plan_readiness(compiled_no_pika, "swap")["ready"])
        self.assertNotIn("--lora", compiled_no_pika["cmd"])
        self.assertNotIn("--steps", compiled_no_pika["cmd"])
        catalog_pika = copy.deepcopy(no_pika)
        catalog_pika["catalog"].append({
            "id": "lora_pika_ref2va_6step", "installed": True,
            "filename": "pika_h3_flex_ref2va_v1_bf16.safetensors",
            "matched_file": "pika_h3_flex_ref2va_v1_bf16.safetensors",
            "abs_path": str(self.pika_lora),
        })
        studio._rocm_image_status(catalog_pika, doc_all["capabilities"], gpu_arch="gfx1100")
        self.assertIn("ref2va", catalog_pika["swap_ready_engines"])
        compiled_catalog_pika = self._compile(
            doc=doc_all, scan=catalog_pika, swap_engine="ref2va", role_desc="a woman")
        self.assertTrue(compiled_catalog_pika["ok"], compiled_catalog_pika["conflicts"])
        self.assertEqual(compiled_catalog_pika["cmd"][compiled_catalog_pika["cmd"].index("--lora") + 1],
                         str(self.pika_lora))
        # Legacy Swap-only doctor declaration still opens only viggle_swap.
        scan_legacy = copy.deepcopy(self.scan)
        studio._rocm_image_status(scan_legacy, self.caps, gpu_arch="gfx1100")
        self.assertEqual(scan_legacy["swap_declared_engines"], ["viggle_swap"])
        self.assertEqual(scan_legacy["swap_ready_engines"], ["viggle_swap"])
        self.assertFalse(scan_legacy["swap_engine_status"]["ref2va"]["declared"])
        self.assertFalse(scan_legacy["swap_engine_status"]["viggle_edit"]["declared"])

    def test_viggle_edit_pins_follow_effective_clip_and_routes_share_timing(self):
        doc_all = self._doc_all()

        def plan_for(engine, meta, **kw):
            data = dict(self.base_req)
            data.update({
                "swap_engine": engine, "frames": None, "pins": "",
                "role_desc": "a woman in a blue coat",
                "custom_prompt": "Edit the scene." if engine == "viggle_edit" else "",
            })
            data.update(kw)
            req = studio.SwapGenReq(**data)
            with patch.object(studio, "scan_models_directory", return_value=self.scan), \
                 patch.object(studio, "find_tool", side_effect=self._find_tool), \
                 patch.object(studio, "probe_media_file", return_value=meta):
                return studio.compile_swap_plan(req, self.cfg, doc_all, is_preview=True)

        meta12 = dict(self.source_meta, duration=12.0, nb_frames=288, fps=24.0)
        meta30 = dict(self.source_meta, duration=5.0, nb_frames=150, fps=30.0)
        # All three routes use the same duration/start/frame resolution.
        for engine in ("viggle_swap", "ref2va", "viggle_edit"):
            with self.subTest(engine=engine):
                preview = plan_for(engine, meta12)
                self.assertTrue(preview["ok"], preview["conflicts"])
                self.assertEqual(preview["effective"]["frames"], 124)
                self.assertEqual(preview["effective"]["grid_frames"], 124)
                self.assertEqual(preview["effective"]["duration_mode"], "preview_5s")
                full = plan_for(engine, meta12, duration_mode="full")
                self.assertTrue(full["ok"], full["conflicts"])
                self.assertEqual(full["effective"]["frames"], 288)
                self.assertEqual(full["effective"]["grid_frames"], 294)
                self.assertEqual(full["effective"]["duration_mode"], "full")
                explicit = plan_for(engine, meta12, frames=120)
                self.assertTrue(explicit["ok"], explicit["conflicts"])
                self.assertEqual(explicit["effective"]["frames"], 120)
                self.assertEqual(explicit["effective"]["grid_frames"], 124)
                self.assertEqual(explicit["cmd"][explicit["cmd"].index("--frames") + 1], "120")
                non24 = plan_for(engine, meta30)
                self.assertTrue(non24["ok"], non24["conflicts"])
                self.assertEqual(non24["effective"]["frames"], 120)
                self.assertEqual(non24["effective"]["frames"], 120)

        # Viggle Edit pins are validated against the effective clip N, not raw source frames.
        ok_preview = plan_for("viggle_edit", meta12, pins="123")
        self.assertTrue(ok_preview["ok"], ok_preview["conflicts"])
        self.assertEqual(ok_preview["effective"]["pins"], "123")
        self.assertIn("pins_out_of_range", self._ids(plan_for("viggle_edit", meta12, pins="124")))
        ok_start = plan_for("viggle_edit", meta12, start_sec=2.0, pins="123")
        self.assertTrue(ok_start["ok"], ok_start["conflicts"])
        self.assertIn("pins_out_of_range", self._ids(
            plan_for("viggle_edit", meta12, start_sec=2.0, pins="124")))
        ok_full = plan_for("viggle_edit", meta12, duration_mode="full", pins="287")
        self.assertTrue(ok_full["ok"], ok_full["conflicts"])
        self.assertEqual(ok_full["effective"]["frames"], 288)
        self.assertIn("pins_out_of_range", self._ids(
            plan_for("viggle_edit", meta12, duration_mode="full", pins="288")))
        ok_30 = plan_for("viggle_edit", meta30, pins="119")
        self.assertTrue(ok_30["ok"], ok_30["conflicts"])
        self.assertEqual(ok_30["effective"]["frames"], 120)
        self.assertIn("pins_out_of_range", self._ids(
            plan_for("viggle_edit", meta30, pins="120")))

    def test_worker_ref2va_and_viggle_edit_metadata_and_commands(self):
        doc_all = self._doc_all()
        with tempfile.TemporaryDirectory() as tmp:
            result, calls = self._worker_env(
                Path(tmp), req_overrides={
                    "swap_engine": "ref2va", "extra_ref_images": [str(self.extra)],
                    "role_desc": "a woman in a blue coat",
                    "custom_prompt": "A woman in a blue coat walks with a bright smile.",
                }, doc=doc_all,
            )
            self.assertIsNone(calls["error"], calls["error"])
            cmd = calls["tela"][0]
            self.assertEqual(cmd[cmd.index("--swap-engine") + 1], "ref2va")
            self.assertEqual(cmd[cmd.index("--lora") + 1], str(self.pika_lora))
            self.assertEqual([cmd[i + 1] for i, x in enumerate(cmd) if x == "--ref"],
                             [str(self.role), str(self.extra)])
            self.assertNotIn("--fit", cmd)
            self.assertNotIn("--pins", cmd)
            self.assertNotIn("--keyframe-until", cmd)
            self.assertEqual(result["swap_engine"], "ref2va")
            self.assertEqual(result["rocm_workflow"], "Ref2VA Classic Swap")
            self.assertEqual(result["lora"], "pika_h3_flex_ref2va_v1_bf16.safetensors")
            meta = json.loads(Path(result["path"]).with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["swap_engine"], "ref2va")
            self.assertEqual(meta["rocm_workflow"], "Ref2VA Classic Swap")
            self.assertEqual(meta["lora"], "pika_h3_flex_ref2va_v1_bf16.safetensors")
            self.assertEqual(meta["params"]["swap_engine"], "ref2va")
            self.assertTrue(meta["audio_verified"])
            self.assertFalse(meta["identity_verified"])
        with tempfile.TemporaryDirectory() as tmp:
            result, calls = self._worker_env(
                Path(tmp), req_overrides={
                    "swap_engine": "viggle_edit", "extra_ref_images": [str(self.extra)],
                    "custom_prompt": "Remove the wind turbine while keeping the sky.",
                    "pins": "0,none",
                }, doc=doc_all,
            )
            self.assertIsNone(calls["error"], calls["error"])
            cmd = calls["tela"][0]
            self.assertEqual(cmd[cmd.index("--swap-engine") + 1], "viggle_edit")
            self.assertEqual(cmd[cmd.index("--pins") + 1], "0,none")
            self.assertEqual(cmd[cmd.index("--fit") + 1], "exact")
            self.assertNotIn("--lora", cmd)
            self.assertEqual([cmd[i + 1] for i, x in enumerate(cmd) if x == "--ref"],
                             [str(self.role), str(self.extra)])
            self.assertEqual(result["swap_engine"], "viggle_edit")
            self.assertEqual(result["rocm_workflow"], "Viggle Remake Edit")
            self.assertEqual(result["pins"], "0,none")
            meta = json.loads(Path(result["path"]).with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["swap_engine"], "viggle_edit")
            self.assertEqual(meta["rocm_workflow"], "Viggle Remake Edit")
            self.assertEqual(meta["pins"], "0,none")
            self.assertEqual(meta["params"]["swap_engine"], "viggle_edit")

    def test_frontend_has_rocm_swap_controls_playback_and_original_copy(self):
        root = Path(__file__).resolve().parents[1]
        frontend = read_frontend_corpus(root)
        for needle in [
            'id="bSwapRocmHint"', 'id="pSwapRocmHint"', 'id="bSwapFrames"', 'id="psSwapFrames"',
            'id="bSwapAttnQuant"', "function setRocmSwapControls",
            "rocmSwapActive()", "rocmSwapMode ? { frames: explicitSwapFrames } : {}",
            "outEl.src = it.url",
            '<video id="vidSwapOut" controls loop playsinline></video>',
            "ROCM_SWAP_ENGINE_CKPTS", "rocmSwapDeclaredEngines",
            "rocmSwapReadyEngines", "rocmSwapEngineReason", "setRocmSwapModeClass",
            "function swapExtraRefLimit", "if (s.startsWith('lora:'))",
            'psKeyframeUntilWrap', 'psCliExtraWrap', "rocmAllowExtra",
            "rocmEngine === 'viggle_edit' ? (state.swap.pins || '') : ''",
            # Original swap copy/placeholders stay intact for ROCm as well as CUDA and all routes.
            '新角色照片', '正面全身 / 半身', '原动作视频', '待编辑原视频',
            '编辑参考图 #1', '修图后的关键帧', 'MP4 / MOV',
            '追加参考图 / 关键帧（可选 &lt;Picture 2..7&gt;，支持拖拽多图）',
            '追加服装 / 道具 / 关键帧参考图（可选 &lt;Picture 2..7&gt;，支持拖拽多图）',
            '自动匹配当前换人/编辑底座', '开始人物替换', '当前片段约 ',
            '输入视频编辑指令（如：移除山坡上的风力发电机，保持光照与镜头运动不变）...',
            # Original pro attention label is preserved; ROCm-only labels stay concise.
            '<div class="lbl">注意力精度 (attn)</div>',
            '<div class="lbl">输出帧数</div>', '<div class="lbl">注意力精度</div>',
            '<option value="auto">自动</option>', "const opts = [['auto', '自动'],",
            "return '原动作视频不含音轨'",
            '当前引擎不支持换人，请更新引擎。',
            # Ref2VA swap only opens the INT4 checkpoint accepted by the real engine.
            "ref2va: ['minimax-h3-ref2va-int4.safetensors']",
            # A: original duration/start controls are restored for ROCm; frames default to auto.
            '<option value="preview_5s">先试 5 秒（推荐）</option>',
            '<option value="full">完整原视频（不限时长）</option>',
            'id="bSwapDur"', 'id="pSwapDur"',
            'id="bSwapFrames" value="" placeholder="自动"',
            'id="psSwapFrames" value="" placeholder="自动"',
            'syncSwapField(\'dur\', state.swap.durMode)',
        ]:
            self.assertIn(needle, frontend)
        for implicit in (
            '.rocm-swap #bSwapDurWrap', '.rocm-swap #pSwapDurWrap',
            '.rocm-swap #psExtraWrap',
            'id="bSwapFrames" value="39"', 'id="psSwapFrames" value="39"',
            "numOr(state.swap.frames, 39)", "syncSwapField('frames', 39)",
            "state.swap.frames = 39",
        ):
            self.assertNotIn(implicit, frontend)
        # Adaptation-only labels, resident experimental/acceptance banners and renamed copy are removed.
        for forbidden in [
            '有声驱动视频', '待编辑有声原视频', '完整单张角色设定图', '整张完整设定图，不裁切',
            '必须包含原声音轨 · MP4 / MOV', '角色参考图 #1', '完整角色参考图 · 可追加参考图',
            '关键帧参考图 · 可追加参考图', '追加关键帧参考图（可选', '追加角色参考图（可选',
            '最多 6 张', 'ROCm 实验性', '界面不宣称身份验证通过', '已核对有声成片输出',
            'stSwapRocmNote', 'identity_verified === false', 'ROCM_SWAP_ENGINE_AUTO_LABELS',
            '开始 Ref2VA 经典换人', '当前输出 ${', 'ROCm 6步', 'ROCm 引擎默认调度',
            '参考图: ${', '已开放 ',
            '输出帧数 (5+17k)', '自动 (ck-int8-tiled)',
            '需要 remake-swap', '需要支持 Viggle Remake Swap', '请上传包含音轨的有声视频',
        ]:
            self.assertNotIn(forbidden, frontend)
        self.assertEqual(frontend.count('<div class="lbl">注意力精度 (attn)</div>'), 1)
        self.assertEqual(frontend.count('<div class="lbl">输出帧数</div>'), 2)
        self.assertNotIn('<video id="vidSwapOut" controls muted', frontend)
        self.assertNotIn('minimax-h3-ref2va-v1.3-int4.safetensors', frontend)
        locale = json.loads((root / 'studio' / 'static' / 'locales' / 'en.json').read_text(encoding='utf-8'))
        self.assertEqual(locale['输出帧数'], 'Output frames')
        self.assertEqual(locale['注意力精度'], 'Attention precision')
        self.assertEqual(locale['自动'], 'Auto')
        self.assertEqual(locale['原动作视频不含音轨'], 'Source motion video has no audio track')
        self.assertEqual(locale['无音轨'], 'no audio track')
        self.assertEqual(locale['当前引擎不支持换人，请更新引擎。'], "This engine doesn’t support character swapping. Please update the engine.")
        self.assertNotIn('当前 ROCm 引擎换人能力不完整', frontend)
        self.assertNotIn('当前 ROCm 引擎不支持视频换人', frontend)
        # Upstream backend i18n coverage requires generic phrase keys (e.g. 需要); only the
        # retired adaptation-only swap copy remains barred from the English dictionary.
        for retired in ('需要 remake-swap', '需要支持 Viggle Remake Swap', '请上传包含音轨的有声视频'):
            self.assertNotIn(retired, locale)

    def test_generic_child_process_env_does_not_inherit_swap_overrides(self):
        cfg = copy.deepcopy(self.cfg)
        manager = studio.TaskManager()
        fake_proc = Mock()
        fake_proc.stdout = io.StringIO("ok\n")
        fake_proc.wait.return_value = 0
        with patch.object(studio.subprocess, "Popen", return_value=fake_proc) as popen, \
             patch.object(manager, "log"), patch.object(studio, "inject_nvidia_cuda_paths"):
            rc = manager.run_cmd(
                [str(self.root / "tela 引擎" / "tela.exe"), "render", "--prompt", "hello"],
                env=studio._tela_runtime_env(cfg),
                capture_tela_hud=False,
            )
        self.assertEqual(rc, 0)
        merged = popen.call_args.kwargs["env"]
        for key in studio._ROCM_SWAP_ENV:
            self.assertNotIn(key, merged)
            self.assertNotIn(key, os.environ)
        self.assertIsNone(merged.get("TELA_VIDEO_PROFILE"))

    def test_cuda_swap_does_not_dispatch_to_rocm_compiler(self):
        cuda_doc = {"backend": "cuda", "gpu_cc": 89, "tela_version": "0.5.20",
                    "vram_total_gb": 16, "vram_free_gb": 15, "capabilities": {}}
        req = studio.SwapGenReq(swap_engine="viggle_swap", role_image="role.png",
                                guide_video="guide.mp4", lora="none")
        with patch.object(studio, "_compile_rocm_swap", side_effect=AssertionError("rocm dispatch")), \
             patch.object(studio, "scan_models_directory", return_value={
                 "available_dit": [], "available_text_encoders": [], "available_loras": [],
                 "catalog": [], "available_refmods": [], "available_upscalers": [],
                 "available_latent_upscalers": [], "available_controlnets": [], "available_dials": [],
             }), \
             patch.object(studio, "find_tool", side_effect=self._find_tool):
            plan = studio.compile_swap_plan(req, {"models_dir": ""}, cuda_doc, is_preview=True)
        self.assertFalse(any(c["id"].startswith("rocm_") for c in plan["conflicts"]))
        self.assertNotEqual(plan["effective"].get("swap_cli"), "remake-swap")
        self.assertNotIn("remake-swap", plan["cmd"])
        self.assertEqual(studio._rocm_video_env({}), {})


if __name__ == "__main__":
    unittest.main()
