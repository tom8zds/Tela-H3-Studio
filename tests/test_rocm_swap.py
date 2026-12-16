"""ROCm Viggle Remake Swap: compiler, worker, queue/UI contracts (offline, no GPU)."""
import copy
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from studio import app as studio
from studio.model_registry import scan_models_directory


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
            "available_loras": [],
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
        self.assertEqual(self._compile(frames=0)["effective"]["frames"], 39)
        self.assertEqual(self._compile(frames=22)["effective"]["frames"], 22)
        self.assertEqual(self._compile(frames=5)["effective"]["frames"], 5)
        bad_frames = self._compile(frames=40)
        self.assertIn("rocm_swap_frames", self._ids(bad_frames))
        self.assertFalse(studio._plan_readiness(bad_frames, "swap")["ready"])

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
            self.assertIn("rocm_swap_guide_duration", self._ids(self._compile(start_sec=4.0)))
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
                if fail_mode == "ffmpeg_fail":
                    return 1
                Path(cmd[-1]).write_bytes(b"preprocessed")
                return 0
            self.assertEqual(cmd[1], "remake-swap")
            calls["tela"].append(list(cmd))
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
            self.assertEqual(ff[ff.index("-frames:v") + 1], "39")
            self.assertEqual(ff[ff.index("-t") + 1], "1.625000")
            self.assertIn("libx264", ff)
            self.assertIn("aac", ff)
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
            self.assertEqual(meta["size"], "736x1312")
            self.assertTrue(meta["rocm_swap"])
            self.assertTrue(meta["audio_verified"])
            self.assertFalse(meta["identity_verified"])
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

    def test_ref2va_and_viggle_edit_commands_and_readiness(self):
        doc_all = self._doc_all()

        # Ref2VA classic swap: explicit --swap-engine, multiple ordered --ref, default schedule.
        ref = self._compile(doc=doc_all, swap_engine="ref2va",
                            extra_ref_images=[str(self.extra)], role_desc="a woman in a blue coat")
        self.assertTrue(ref["ok"], ref["conflicts"])
        cmd = ref["cmd"]
        self.assertEqual(cmd[1], "remake-swap")
        self.assertEqual(cmd[cmd.index("--swap-engine") + 1], "ref2va")
        refs = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--ref"]
        self.assertEqual(refs, [str(self.role), str(self.extra)])
        for flag in ("--pins", "--keyframe-until"):
            self.assertNotIn(flag, cmd)
        for flag in ("--steps", "--cfg", "--sampler", "--knots", "--shift"):
            self.assertNotIn(flag, cmd)
        eff = ref["effective"]
        self.assertEqual(eff["swap_engine"], "ref2va")
        self.assertEqual(eff["swap_cli"], "remake-swap")
        self.assertEqual(eff["rocm_workflow"], "Ref2VA Classic Swap")
        self.assertEqual(eff["sampler"], "")
        self.assertEqual(eff["steps"], 0)
        self.assertEqual(eff["cfg"], 1.0)
        self.assertEqual(eff["ref_images"], [str(self.role), str(self.extra)])
        self.assertIn("Ref2VA 经典换人", ref["vram_plan"]["summary"])
        self.assertIn("引擎默认调度", ref["vram_plan"]["summary"])
        self.assertNotIn("Euler 6 步", ref["vram_plan"]["summary"])
        self.assertNotIn("CFG 1", ref["vram_plan"]["summary"])

        # Viggle Edit: explicit --swap-engine, keyframe --pins one entry per reference image.
        edit = self._compile(doc=doc_all, swap_engine="viggle_edit",
                             extra_ref_images=[str(self.extra)],
                             custom_prompt="Remove the wind turbine, keep the sky and camera motion.",
                             pins="0,none")
        self.assertTrue(edit["ok"], edit["conflicts"])
        ecmd = edit["cmd"]
        self.assertEqual(ecmd[ecmd.index("--swap-engine") + 1], "viggle_edit")
        self.assertEqual(ecmd[ecmd.index("--pins") + 1], "0,none")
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
        # More than six appended references is rejected on the new routes.
        extras = [str(self.extra)] * 7
        self.assertIn("rocm_swap_ref", self._ids(self._compile(
            doc=doc_all, swap_engine="ref2va", extra_ref_images=extras)))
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
        # Legacy Swap-only doctor declaration still opens only viggle_swap.
        scan_legacy = copy.deepcopy(self.scan)
        studio._rocm_image_status(scan_legacy, self.caps, gpu_arch="gfx1100")
        self.assertEqual(scan_legacy["swap_declared_engines"], ["viggle_swap"])
        self.assertEqual(scan_legacy["swap_ready_engines"], ["viggle_swap"])
        self.assertFalse(scan_legacy["swap_engine_status"]["ref2va"]["declared"])
        self.assertFalse(scan_legacy["swap_engine_status"]["viggle_edit"]["declared"])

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
            self.assertEqual([cmd[i + 1] for i, x in enumerate(cmd) if x == "--ref"],
                             [str(self.role), str(self.extra)])
            self.assertNotIn("--pins", cmd)
            self.assertEqual(result["swap_engine"], "ref2va")
            self.assertEqual(result["rocm_workflow"], "Ref2VA Classic Swap")
            meta = json.loads(Path(result["path"]).with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["swap_engine"], "ref2va")
            self.assertEqual(meta["rocm_workflow"], "Ref2VA Classic Swap")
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
        html = (Path(__file__).resolve().parents[1] / "studio" / "static" / "index.html").read_text(encoding="utf-8")
        for needle in [
            'id="bSwapRocmHint"', 'id="pSwapRocmHint"', 'id="bSwapFrames"', 'id="psSwapFrames"',
            'id="bSwapAttnQuant"', "function setRocmSwapControls",
            "rocmSwapActive()", "frames: rocmSwapMode",
            "document.getElementById('vidSwapOut').src = it.url",
            '<video id="vidSwapOut" controls loop playsinline></video>',
            "ROCM_SWAP_ENGINE_CKPTS", "rocmSwapDeclaredEngines",
            "rocmSwapReadyEngines", "rocmSwapEngineReason", "setRocmSwapModeClass",
            'id="psKeyframeUntilWrap"', 'id="psCliExtraWrap"', "rocmAllowExtra",
            "rocmEngine === 'viggle_edit' ? (state.swap.pins || '') : ''",
            # Original swap copy/placeholders stay intact for ROCm as well as CUDA and all routes.
            '新角色照片', '正面全身 / 半身', '原动作视频', '待编辑原视频',
            '编辑参考图 #1', '修图后的关键帧', 'MP4 / MOV',
            '追加关键帧 / 参考图（多帧锚定时用）',
            '追加服装 / 道具 / 关键帧参考图（可选 &lt;Picture 2..7&gt;）',
            '自动匹配当前换人/编辑底座', '开始人物替换', '当前片段约 ',
            '输入视频编辑指令（如：移除山坡上的风力发电机，保持光照与镜头运动不变）...',
            # Original pro attention label is preserved; ROCm-only labels stay concise.
            '<div class="lbl">注意力精度 (attn)</div>',
            '<div class="lbl">输出帧数</div>', '<div class="lbl">注意力精度</div>',
            '<option value="auto">自动</option>', "const opts = [['auto', '自动'],",
            "toast('原动作视频不含音轨')",
            '当前 ROCm 引擎换人能力不完整：缺少 remake-swap / swap_engines / swap_attention，请更新 ROCm 引擎；CUDA 版换人不受影响。',
            '当前 ROCm 引擎不支持视频换人；请更新 ROCm 引擎（支持 Viggle Remake Swap / remake-swap 的 gfx1100 引擎），CUDA 版换人不受影响。',
        ]:
            self.assertIn(needle, html)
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
            self.assertNotIn(forbidden, html)
        self.assertEqual(html.count('<div class="lbl">注意力精度 (attn)</div>'), 1)
        self.assertEqual(html.count('<div class="lbl">输出帧数</div>'), 2)
        self.assertNotIn('<video id="vidSwapOut" controls muted', html)
        locale = json.loads((Path(__file__).resolve().parents[1] / 'studio' / 'static' / 'locales' / 'en.json').read_text(encoding='utf-8'))
        self.assertEqual(locale['输出帧数'], 'Output frames')
        self.assertEqual(locale['注意力精度'], 'Attention precision')
        self.assertEqual(locale['自动'], 'Auto')
        self.assertEqual(locale['原动作视频不含音轨'], 'Source motion video has no audio track')
        self.assertEqual(locale['无音轨'], 'no audio track')
        self.assertIn('remake-swap / swap_engines / swap_attention', locale['当前 ROCm 引擎换人能力不完整：缺少 remake-swap / swap_engines / swap_attention，请更新 ROCm 引擎；CUDA 版换人不受影响。'])
        self.assertNotIn('需要', locale)
        self.assertNotIn('请上传包含音轨的有声视频', locale)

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
