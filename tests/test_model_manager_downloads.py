"""Model-manager download flows: ROCm catalog resolution, single/bundle APIs and worker."""
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import app as studio
from studio import model_registry


def _write_valid_vae(path: Path, size: int = 5 * 1024 * 1024) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}
    raw = json.dumps(header).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        fh.truncate(size)


ROCM_DOC = {
    "backend": "rocm", "gpu_cc": 0, "tela_version": "0.1.0-rocm",
    "vram_total_gb": 16, "vram_free_gb": 15,
    "capabilities": {"inpaint": True, "dit_quant": ["w4a8", "int8"]},
    "recommended_precision": "w4a8",
}

CUDA_DOC = {
    "backend": "cuda", "gpu_cc": 89, "tela_version": "0.5.20",
    "vram_total_gb": 24, "vram_free_gb": 22,
    "capabilities": {},
    "recommended_precision": "int4",
}

CORE_IDS = ["qwen3vl_int8", "video_vae_int8", "audio_vae_fp32", "image_vae_2d"]


class ModelManagerBundleResolutionTests(unittest.TestCase):
    def test_rocm_full_playstyle_resolution_uses_compatible_weights(self):
        catalog = {m["id"]: m for m in model_registry.MODEL_CATALOG}
        expected = CORE_IDS + [
            "dit_ref2va_int4", "lora_pika_ref2va_6step",
            "dit_image_w4a8",
            "dit_fl2va_int4", "lora_lightx2v_fl2va_8step",
            "dit_viggle_remake_swap_int4", "dit_viggle_remake_edit_int4",
            "relayvsr_x2_dit", "relayvsr_x2_vae",
            "relayvsr_x4_dit", "relayvsr_x4_vae",
            "seedvr2_3b_dit", "seedvr2_ema_vae",
            "seedvr2_7b_sharp_dit",
            "latent_upscaler_3d_conv", "latent_upscaler_lms_v01",
            "controlnet_union_v2_int8",
        ]
        ids = model_registry.build_bundle_model_ids(
            "w4a8",
            ["swap", "image", "video", "remake", "upscale_relayvsr", "upscale_relayvsr_x4",
             "upscale_seedvr2_3b", "upscale_seedvr2_7b", "latent_upscaler", "latent_upscaler_lms",
             "controlnet_v2", "swap", "image"],
            gpu_cc=0, rocm=True,
        )
        self.assertEqual(ids, expected)
        # Deduplicated and every id exists in the catalog with a ROCm-compatible weight role.
        self.assertEqual(len(ids), len(set(ids)))
        for mid in ids:
            self.assertIn(mid, catalog)
        self.assertEqual(catalog["qwen3vl_int8"]["precision"], "int8")
        self.assertEqual(catalog["dit_ref2va_int4"]["precision"], "int4")
        self.assertEqual(catalog["dit_fl2va_int4"]["precision"], "int4")
        self.assertEqual(catalog["dit_viggle_remake_swap_int4"]["precision"], "int4")
        self.assertEqual(catalog["dit_viggle_remake_edit_int4"]["precision"], "int4")
        # Local image checkpoints are source-less and resolved for the selected image precision.
        for prec in ("w4a8", "int8"):
            image_ids = model_registry.build_bundle_model_ids(prec, ["image"], rocm=True)
            self.assertEqual(image_ids, CORE_IDS + [f"dit_image_{prec}"])
            self.assertFalse(catalog[f"dit_image_{prec}"].get("hf_repo"))
            self.assertFalse(catalog[f"dit_image_{prec}"].get("ms_repo"))
        with self.assertRaises(ValueError):
            model_registry.build_bundle_model_ids("int4", ["image"], rocm=True)

    def test_cuda_resolution_is_unchanged(self):
        ids = model_registry.build_bundle_model_ids(
            "int4", ["swap", "image", "video", "remake", "upscale_relayvsr"], gpu_cc=89)
        self.assertEqual(ids, [
            "qwen3vl_int4", "video_vae_int8", "audio_vae_fp32", "image_vae_2d",
            "dit_ref2va_int4", "lora_pika_ref2va_6step",
            "dit_image_int4",
            "dit_fl2va_int4", "lora_lightx2v_fl2va_8step",
            "dit_viggle_remake_swap_int4", "dit_viggle_remake_edit_int4",
            "relayvsr_x2_dit", "relayvsr_x2_vae",
        ])
        self.assertEqual(model_registry.build_bundle_model_ids("nvfp4", ["swap"], gpu_cc=120),
                         ["qwen3vl_nvfp4_awq", "video_vae_int8", "audio_vae_fp32", "image_vae_2d",
                          "dit_ref2va_nvfp4", "lora_pika_ref2va_6step"])
        self.assertEqual(model_registry.build_bundle_model_ids("int8", ["remake"], gpu_cc=89)[-2:],
                         ["dit_viggle_remake_swap_int8", "dit_viggle_remake_edit_int8"])
        self.assertEqual(model_registry.build_bundle_model_ids("int4", [], gpu_cc=89), [
            "qwen3vl_int4", "video_vae_int8", "audio_vae_fp32", "image_vae_2d",
            "dit_ref2va_int4", "lora_pika_ref2va_6step"])


class ModelManagerDownloadApiTests(unittest.TestCase):
    def _scan(self):
        return {
            "catalog": [{"id": m["id"], "installed": False} for m in model_registry.MODEL_CATALOG],
            "available_dit": [], "available_text_encoders": [], "available_image_vaes": [],
        }

    def test_single_and_bundle_entry_points_queue_exact_ids(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(studio, "load_config", return_value={"models_dir": tmp}), \
             patch.object(studio, "save_config"), patch.object(studio, "set_persistent_env_models"), \
             patch.object(studio, "run_tela_doctor", return_value=ROCM_DOC), \
             patch.object(studio, "scan_models_directory", return_value=self._scan()), \
             patch.object(studio.TASKS, "start_task") as start:
            res_single = studio.api_download_models(
                studio.DownloadReq(model_ids=["lora_lightx2v_fl2va_8step"]))
            self.assertEqual(res_single, {"ok": True})
            self.assertEqual(start.call_args.args[3], ["lora_lightx2v_fl2va_8step"])
            start.reset_mock()

            res = studio.api_download_bundle(studio.DownloadBundleReq(
                path=tmp, precision="w4a8",
                playstyles=["image", "video", "swap", "remake", "upscale_relayvsr"]))
            expected = CORE_IDS + [
                "dit_ref2va_int4", "lora_pika_ref2va_6step",
                "dit_image_w4a8",
                "dit_fl2va_int4", "lora_lightx2v_fl2va_8step",
                "dit_viggle_remake_swap_int4", "dit_viggle_remake_edit_int4",
                "relayvsr_x2_dit", "relayvsr_x2_vae",
            ]
            expected_queued = [mid for mid in expected if mid != "dit_image_w4a8"]
            self.assertTrue(res["ok"])
            self.assertEqual(res["precision"], "w4a8")
            self.assertEqual(res["local_model_ids"], ["dit_image_w4a8"])
            self.assertEqual(res["model_ids"], expected_queued)
            self.assertEqual(res["queued_models"], len(expected_queued))
            self.assertEqual(start.call_args.args[3], expected_queued)
            self.assertNotIn("dit_image_w4a8", start.call_args.args[3])

    def test_rocm_auto_precision_and_unsupported_precision(self):
        for recommended, expected_prec in (("w4a8", "w4a8"), ("int8", "int8"), ("auto", "w4a8")):
            with self.subTest(recommended=recommended), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(studio, "load_config", return_value={"models_dir": tmp}), \
                 patch.object(studio, "save_config"), patch.object(studio, "set_persistent_env_models"), \
                 patch.object(studio, "run_tela_doctor",
                              return_value={**ROCM_DOC, "recommended_precision": recommended}), \
                 patch.object(studio, "scan_models_directory", return_value=self._scan()), \
                 patch.object(studio.TASKS, "start_task") as start:
                res = studio.api_download_bundle(studio.DownloadBundleReq(
                    path=tmp, precision="auto", playstyles=["image"]))
                self.assertEqual(res["precision"], expected_prec)
                self.assertEqual(res["local_model_ids"], [f"dit_image_{expected_prec}"])
                self.assertIn("qwen3vl_int8", res["model_ids"])
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(studio, "load_config", return_value={"models_dir": tmp}), \
             patch.object(studio, "save_config") as save, \
             patch.object(studio, "run_tela_doctor", return_value=ROCM_DOC), \
             patch.object(studio.TASKS, "start_task") as start:
            with self.assertRaises(studio.HTTPException) as ctx:
                studio.api_download_bundle(studio.DownloadBundleReq(
                    path=tmp, precision="int4", playstyles=["video"]))
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("W4A8", ctx.exception.detail)
            save.assert_not_called()
            start.assert_not_called()

    def test_download_is_independent_of_engine_inference_capabilities(self):
        # Engine exposes no video/swap/upscale inference capabilities, yet bundle download succeeds.
        doc = {**ROCM_DOC, "capabilities": {"dit_quant": ["w4a8", "int8"]}}
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(studio, "load_config", return_value={"models_dir": tmp}), \
             patch.object(studio, "save_config"), patch.object(studio, "set_persistent_env_models"), \
             patch.object(studio, "run_tela_doctor", return_value=doc), \
             patch.object(studio, "scan_models_directory", return_value=self._scan()), \
             patch.object(studio.TASKS, "start_task") as start:
            res = studio.api_download_bundle(studio.DownloadBundleReq(
                path=tmp, precision="w4a8", playstyles=["video", "remake", "upscale_relayvsr"]))
            self.assertTrue(res["ok"])
            self.assertEqual(res["local_model_ids"], [])
            self.assertEqual(res["model_ids"], CORE_IDS + [
                "dit_fl2va_int4", "lora_lightx2v_fl2va_8step",
                "dit_viggle_remake_swap_int4", "dit_viggle_remake_edit_int4",
                "relayvsr_x2_dit", "relayvsr_x2_vae",
            ])
            self.assertEqual(start.call_args.args[3], res["model_ids"])
            # Inference readiness protection is unaffected.
            for kind in ("video", "swap", "upscale"):
                plan = studio._preview_render_plan(studio.PreviewCmdReq(task=kind, params={}), {}, doc)
                self.assertFalse(plan["readiness"]["ready"])
                self.assertEqual(plan["conflicts"][0]["id"], "rocm_workflow_missing")
                with self.assertRaises(studio.HTTPException):
                    studio._enqueue_render_batch(kind, studio.VideoGenReq(), {}, doc, source="mcp")

    def test_source_less_local_image_weights_keep_directory_guidance(self):
        installed_except_local = self._scan()
        for c in installed_except_local["catalog"]:
            if c["id"] not in ("dit_image_w4a8", "dit_image_int8"):
                c["installed"] = True
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(studio, "load_config", return_value={"models_dir": tmp}), \
             patch.object(studio, "save_config") as save, patch.object(studio, "set_persistent_env_models"), \
             patch.object(studio, "run_tela_doctor", return_value=ROCM_DOC), \
             patch.object(studio, "scan_models_directory", return_value=installed_except_local), \
             patch.object(studio.TASKS, "start_task") as start:
            for mid in ("dit_image_w4a8", "dit_image_int8"):
                with self.assertRaises(studio.HTTPException) as ctx:
                    studio.api_download_models(studio.DownloadReq(model_ids=[mid]))
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertIn("关联本地 ROCm H3 Image 底座目录", ctx.exception.detail)
            for prec in ("w4a8", "int8"):
                with self.assertRaises(studio.HTTPException) as ctx:
                    studio.api_download_bundle(studio.DownloadBundleReq(
                        path=tmp, precision=prec, playstyles=["image"]))
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertIn("关联本地 ROCm H3 Image 底座目录", ctx.exception.detail)
            save.assert_not_called()
            start.assert_not_called()

            # When another package still has downloadable files, only those are queued.
            installed_except_local["catalog"] = [
                {**c, "installed": c["id"] not in ("lora_lightx2v_fl2va_8step", "dit_image_w4a8")}
                for c in installed_except_local["catalog"]
            ]
            res = studio.api_download_bundle(studio.DownloadBundleReq(
                path=tmp, precision="w4a8", playstyles=["image", "video"]))
            self.assertEqual(res["local_model_ids"], ["dit_image_w4a8"])
            self.assertEqual(res["model_ids"], ["lora_lightx2v_fl2va_8step"])
            self.assertEqual(start.call_args.args[3], ["lora_lightx2v_fl2va_8step"])

    def test_cuda_bundle_api_has_no_local_rocm_gating(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(studio, "load_config", return_value={"models_dir": tmp}), \
             patch.object(studio, "save_config"), patch.object(studio, "set_persistent_env_models"), \
             patch.object(studio, "run_tela_doctor", return_value=CUDA_DOC), \
             patch.object(studio, "scan_models_directory", return_value=self._scan()), \
             patch.object(studio.TASKS, "start_task") as start:
            res = studio.api_download_bundle(studio.DownloadBundleReq(
                path=tmp, precision="int4", playstyles=["image", "video", "swap", "remake"]))
            self.assertEqual(res["precision"], "int4")
            self.assertEqual(res["local_model_ids"], [])
            self.assertEqual(res["model_ids"], [
                "qwen3vl_int4", "video_vae_int8", "audio_vae_fp32", "image_vae_2d",
                "dit_ref2va_int4", "lora_pika_ref2va_6step",
                "dit_image_int4", "dit_fl2va_int4", "lora_lightx2v_fl2va_8step",
                "dit_viggle_remake_swap_int4", "dit_viggle_remake_edit_int4",
            ])
            self.assertEqual(start.call_args.args[3], res["model_ids"])


class ModelManagerDownloadWorkerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "models"
        self.root.mkdir()
        self.catalog = [
            {"id": "vae_a", "name": "VAE A", "category": "vae", "filename": "a.safetensors",
             "size_gb": 1, "ms_repo": "fixture/model", "ms_path": "vae/a.safetensors",
             "hf_repo": "fixture/model", "hf_path": "vae/a.safetensors"},
            {"id": "vae_b", "name": "VAE B", "category": "vae", "filename": "b.safetensors",
             "size_gb": 1, "ms_repo": None, "ms_path": None,
             "hf_repo": "fixture/model", "hf_path": "vae/b.safetensors"},
            {"id": "local_w", "name": "Local Only", "category": "vae", "filename": "local.safetensors",
             "size_gb": 1, "ms_repo": None, "ms_path": None, "hf_repo": None, "hf_path": None},
        ]
        self.calls = []
        self.logs = []
        self.transitions = []

    def tearDown(self):
        self._tmp.cleanup()

    def _make_manager(self):
        manager = studio.TaskManager()
        manager.log = lambda msg, *a, **kw: self.logs.append(msg)
        orig_set = manager.set_download_item

        def record_set(model_id, **fields):
            self.transitions.append((model_id, dict(fields)))
            orig_set(model_id, **fields)

        manager.set_download_item = record_set

        def run_cmd(cmd, cwd=None, env=None, **kwargs):
            cmd = [str(c) for c in cmd]
            self.calls.append({"cmd": cmd, "env": dict(env or {})})
            script = cmd[3] if len(cmd) > 3 else ""
            rel_path = cmd[5] if len(cmd) > 5 else ""
            local_dir = Path(cmd[6]) if len(cmd) > 6 else self.root
            target = local_dir / rel_path
            if "model_file_download" in script:
                if rel_path.endswith("b.safetensors"):
                    return 1
                _write_valid_vae(target)
                return 0
            endpoint = (env or {}).get("HF_ENDPOINT", "")
            if endpoint == "https://hf-mirror.com":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"partial from mirror")
                return 1
            if endpoint == "https://huggingface.co":
                self.resumed_bytes = target.read_bytes() if target.exists() else None
            _write_valid_vae(target)
            return 0

        manager.run_cmd = run_cmd
        return manager

    def test_single_ids_dedup_progress_and_source_fallback_preserve_resume_and_integrity(self):
        manager = self._make_manager()
        tmp_dl = self.root / "_studio_dl_tmp"
        tmp_dl.mkdir()
        (tmp_dl / "resume.marker").write_bytes(b"keep")
        with patch.multiple(studio, MODEL_CATALOG=self.catalog, TASKS=manager), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "_worker_fix_cublas") as cuda, \
             patch.object(studio, "_worker_fix_ffmpeg") as ffmpeg, \
             patch.object(studio, "_ensure_download_sdks") as sdks:
            result = studio._worker_download_models(["vae_a", "vae_a", "vae_b"], self.root)
            self.assertEqual(result, {"ok": True, "completed": ["a.safetensors", "b.safetensors"]})
            cuda.assert_not_called()
            ffmpeg.assert_not_called()
            sdks.assert_called_once()
        self.assertEqual([item["id"] for item in manager.download_snapshot()], ["vae_a", "vae_b"])
        states = {item["id"]: item["state"] for item in manager.download_snapshot()}
        self.assertEqual(states, {"vae_a": "installed", "vae_b": "installed"})
        sources = {item["id"]: item["source"] for item in manager.download_snapshot()}
        self.assertEqual(sources, {"vae_a": "ModelScope", "vae_b": "HuggingFace 官方源"})
        # ModelScope primary for vae_a; HF mirror fails then official HF succeeds for vae_b.
        scripts = ["model_file_download" in c["cmd"][3] for c in self.calls]
        self.assertEqual(scripts, [True, False, False])
        endpoints = [c["env"].get("HF_ENDPOINT") for c in self.calls]
        self.assertEqual(endpoints, [None, "https://hf-mirror.com", "https://huggingface.co"])
        # ModelScope stages per model; HF stages under the shared resumable local_dir and
        # the official retry sees the partial file left by the failed mirror attempt.
        self.assertEqual(Path(self.calls[0]["cmd"][6]), tmp_dl / "modelscope" / "vae_a")
        self.assertEqual(Path(self.calls[1]["cmd"][6]), tmp_dl)
        self.assertEqual(Path(self.calls[2]["cmd"][6]), tmp_dl)
        self.assertEqual(self.resumed_bytes, b"partial from mirror")
        self.assertEqual((tmp_dl / "resume.marker").read_bytes(), b"keep")
        self.assertTrue((self.root / "vae" / "a.safetensors").is_file())
        self.assertTrue((self.root / "vae" / "b.safetensors").is_file())
        # Progress transitions include source selection, verifying and installed.
        vae_a_updates = [f for mid, f in self.transitions if mid == "vae_a"]
        self.assertTrue(any(f.get("state") == "downloading" for f in vae_a_updates))
        self.assertTrue(any(f.get("source") == "ModelScope" for f in vae_a_updates))
        self.assertTrue(any(f.get("state") == "verifying" for f in vae_a_updates))
        self.assertTrue(any(f.get("state") == "installed" for f in vae_a_updates))

    def test_integrity_check_rejects_truncated_stage_file(self):
        manager = self._make_manager()

        def bad_run_cmd(cmd, cwd=None, env=None, **kwargs):
            cmd = [str(c) for c in cmd]
            self.calls.append({"cmd": cmd, "env": dict(env or {})})
            target = Path(cmd[6]) / cmd[5]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"truncated partial")
            return 0

        manager.run_cmd = bad_run_cmd
        with patch.multiple(studio, MODEL_CATALOG=self.catalog, TASKS=manager), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "_ensure_download_sdks"):
            with self.assertRaisesRegex(RuntimeError, "下载失败或文件校验未通过"):
                studio._worker_download_models(["vae_a"], self.root)
        self.assertFalse((self.root / "vae" / "a.safetensors").exists())
        self.assertEqual(manager.download_snapshot()[0]["state"], "failed")
        # ModelScope plus both HF fallbacks were attempted; none published.
        self.assertEqual(len(self.calls), 3)

    def test_existing_valid_file_is_skipped_and_invalid_file_is_preserved_on_rocm(self):
        valid = self.root / "vae" / "a.safetensors"
        _write_valid_vae(valid)
        manager = self._make_manager()
        with patch.multiple(studio, MODEL_CATALOG=self.catalog, TASKS=manager), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "_ensure_download_sdks"):
            result = studio._worker_download_models(["vae_a"], self.root)
        self.assertEqual(result["completed"], ["a.safetensors"])
        self.assertEqual(self.calls, [])
        self.assertEqual(manager.download_snapshot()[0]["state"], "installed")

        bad = self.root / "vae" / "b.safetensors"
        bad.write_bytes(b"existing custom weights")
        manager2 = self._make_manager()
        with patch.multiple(studio, MODEL_CATALOG=self.catalog, TASKS=manager2), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "_ensure_download_sdks"):
            with self.assertRaisesRegex(RuntimeError, "保留现有文件"):
                studio._worker_download_models(["vae_b"], self.root)
        self.assertEqual(bad.read_bytes(), b"existing custom weights")
        self.assertEqual(self.calls, [])
        self.assertEqual(manager2.download_snapshot()[0]["state"], "failed")

    def test_source_less_local_weights_require_linked_directory(self):
        self.catalog.append({**self.catalog[2], "id": "dit_image_w4a8",
                             "filename": "local_image.safetensors"})
        manager = self._make_manager()
        with patch.multiple(studio, MODEL_CATALOG=self.catalog, TASKS=manager), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=True), \
             patch.object(studio, "_ensure_download_sdks") as sdks:
            with self.assertRaisesRegex(RuntimeError, "关联本地模型目录"):
                studio._worker_download_models(["dit_image_w4a8"], self.root)
            with self.assertRaisesRegex(RuntimeError, "关联本地模型目录"):
                studio._worker_download_models(["local_w"], self.root)
            sdks.assert_not_called()
        self.assertEqual(self.calls, [])
        self.assertFalse((self.root / "vae" / "local.safetensors").exists())

    def test_non_rocm_worker_still_runs_cuda_and_ffmpeg_self_checks(self):
        manager = self._make_manager()

        def run_cmd(cmd, cwd=None, env=None, **kwargs):
            cmd = [str(c) for c in cmd]
            self.calls.append({"cmd": cmd, "env": dict(env or {})})
            if "model_file_download" in cmd[3]:
                target = Path(cmd[6]) / cmd[5]
                _write_valid_vae(target)
                return 0
            target = Path(cmd[6]) / cmd[5]
            _write_valid_vae(target)
            return 0

        manager.run_cmd = run_cmd
        with patch.multiple(studio, MODEL_CATALOG=self.catalog, TASKS=manager), \
             patch.object(studio, "_tela_binary_is_rocm", return_value=False), \
             patch.object(studio, "check_cuda_runtime_details", return_value={"ok": False}), \
             patch.object(studio, "find_tool", return_value=""), \
             patch.object(studio, "_worker_fix_cublas") as cuda, \
             patch.object(studio, "_worker_fix_ffmpeg") as ffmpeg, \
             patch.object(studio, "_ensure_download_sdks"):
            result = studio._worker_download_models(["vae_a"], self.root)
        self.assertEqual(result["completed"], ["a.safetensors"])
        cuda.assert_called_once()
        ffmpeg.assert_called_once()


if __name__ == "__main__":
    unittest.main()
