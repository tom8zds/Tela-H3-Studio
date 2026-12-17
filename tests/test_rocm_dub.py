"""ROCm lossless video dub: capability gates, CLI contract, conflicts and argv."""
import copy
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import app as studio

FORBIDDEN_DUB_FLAGS = {
    "--frames", "--extend", "--canvas", "--mask", "--ref", "--first-frame",
    "--last-frame", "--lora", "--video-preset", "--step-cache", "--step-cache-thresh",
    "--step-cache-alpha", "--knots", "--spark", "--window-frames", "--window-overlap",
    "--upscaler", "--latent-upscaler", "--controlnet", "--shots", "--guide",
    "--swap-engine", "--pins", "--keyframe-until",
}
ALLOWED_DUB_FLAGS = {
    "--models", "--checkpoint", "--text-encoder", "--video-vae", "--audio-vae",
    "--tokenizer", "--prompt", "--prompt-neg", "--size", "--audio", "--steps",
    "--sampler", "--shift", "--cfg", "--seed", "--quant", "--device",
    "--ram-budget", "--vram-budget", "--ffmpeg", "--ffprobe", "--dub", "-o",
    "--crf", "--pix-fmt",
}


def parse_pairs(argv):
    """Split the flat engine argv into (dict, pairs) and assert no malformed/duplicate keys."""
    assert argv and argv[0] and argv[1] == "render", argv[:3]
    body = argv[2:]
    assert len(body) % 2 == 0, body
    pairs = [(body[i], body[i + 1]) for i in range(0, len(body), 2)]
    for key, val in pairs:
        assert key.startswith("-"), key
        assert val != "", (key, val)
    keys = [k for k, _ in pairs]
    assert len(keys) == len(set(keys)), keys
    return dict(pairs), pairs


class RocmDubTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="rocm dub unit-")
        self.root = Path(self._tmp.name)
        self.models = self.root / "模型 目录"
        self.tok_dir = self.models / "text_encoders" / "qwen25_tokenizer"
        self.tok_dir.mkdir(parents=True)
        (self.tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
        (self.tok_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        self.video_vae = self.models / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors"
        self.audio_vae = self.models / "vae" / "minimax_h3_audio_vae_fp32.safetensors"
        self.fl2va = self.models / "diffusion_models" / "minimax-h3-fl2va-int4.safetensors"
        self.ref2va = self.models / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors"
        self.text_enc = self.models / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
        for f in (self.video_vae, self.audio_vae, self.fl2va, self.ref2va, self.text_enc):
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"placeholder")
        self.source_dir = self.root / "素材 目录"
        self.source_dir.mkdir()
        self.source = self.source_dir / "待配音 源 视频.mp4"
        self.source.write_bytes(b"fake source container")
        self.out_dir = self.root / "输出 目录"
        self.out_dir.mkdir()
        self.out = self.out_dir / "配好的 成片.mp4"
        self.ffmpeg = str(self.root / "工具 目录" / "ffmpeg")
        self.ffprobe = str(self.root / "工具 目录" / "ffprobe")
        self.cfg = {"models_dir": str(self.models), "text_quant": "auto", "comfyui_fallback": False}
        self.probe_meta = {
            "probed": True, "width": 640, "height": 360, "nb_frames": 24,
            "duration": 1.0, "fps": 24.0, "has_audio": True, "rotation": 0,
        }
        self.doc = {
            "backend": "rocm", "hip_device_ok": True, "gpu_count": 1, "gpu_device": 0,
            "gpu_arch": "gfx1100", "vram_total_gb": 16.0, "vram_free_gb": 14.0,
            "tela_version": "0.1.0-rocm",
            "capabilities": {
                "video": True, "text_to_video": True, "video_audio": True,
                "video_dub": True, "video_dub_device_validated": False,
                "video_attention": ["bf16", "bf16-wmma", "ck-int8-tiled", "ck-sol-tiled"],
            },
        }
        self.scan = {
            "available_dit": [
                {"filename": "viggle-remake-swap-int4.safetensors", "role": "remake_swap",
                 "precision": "int4", "rocm_video_int4": False},
                {"filename": "minimax-h3-ref2va-int4.safetensors", "role": "ref2va",
                 "precision": "int4", "rocm_video_int4": True, "abs_path": str(self.ref2va)},
                {"filename": "minimax-h3-fl2va-int4.safetensors", "role": "fl2va",
                 "precision": "int4", "rocm_video_int4": True, "abs_path": str(self.fl2va)},
            ],
            "available_text_encoders": [
                {"filename": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                 "precision": "int8", "abs_path": str(self.text_enc)},
                {"filename": "qwen3vl_int4.safetensors", "precision": "int4"},
            ],
            "catalog": [
                {"id": "video_vae_int8", "installed": True, "abs_path": str(self.video_vae)},
                {"id": "audio_vae_fp32", "installed": True, "abs_path": str(self.audio_vae)},
            ],
            "available_loras": [],
            "qwen_tokenizer_dir": str(self.tok_dir),
        }

    def tearDown(self):
        self._tmp.cleanup()

    def _find_tool(self, name):
        tools = {"ffmpeg": self.ffmpeg, "ffprobe": self.ffprobe}
        return tools.get(name)

    def plan(self, *, cfg_doc=None, doc=None, scan=None, out=None, prompt_arg="@prompt 文件.txt",
             neg_arg="", preview=False, probe_meta=None, tools="default", **kwargs):
        data = dict(
            prompt="雨夜街道的环境声与脚步", video_submode="dub", dub_video=str(self.source),
            audio_mode="generate", aspect="16:9", mp="0.98", seconds=1, seed=42,
            steps=0, cfg=1.0, sampler="auto", shift="", checkpoint="auto",
            text_encoder="auto", lora="none",
        )
        data.update(kwargs)
        req = studio.VideoGenReq(**data)
        cfg_doc = self.cfg if cfg_doc is None else cfg_doc
        doc_doc = self.doc if doc is None else doc
        scan_doc = scan if scan is not None else self.scan
        out_path = self.out if out is None else out
        probe = self.probe_meta if probe_meta is None else probe_meta
        if tools == "default":
            find_side = lambda name: self._find_tool(name)
            find_ctx = patch.object(studio, "find_tool", side_effect=find_side)
        elif tools == "none":
            find_ctx = patch.object(studio, "find_tool", return_value=None)
        else:
            mapping = tools
            find_ctx = patch.object(studio, "find_tool", side_effect=lambda n: mapping.get(n))
        with patch.object(studio, "scan_models_directory", return_value=copy.deepcopy(scan_doc)), \
             find_ctx, \
             patch.object(studio, "probe_media_file", side_effect=lambda p: dict(probe)):
            return studio.compile_video_plan(
                req, cfg_doc, doc_doc, out_path_str=str(out_path), prompt_arg=prompt_arg,
                neg_prompt_arg=neg_arg, is_preview=preview,
            )

    @staticmethod
    def conflict_ids(plan):
        return {c["id"] for c in plan["conflicts"]}

    def test_standard_entry_compiles_dub_argv_with_spaces(self):
        p = self.plan()
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(p["conflicts"], [])
        self.assertTrue(p["has_errors"] is False)
        argv = p["cmd"]
        pairs, _ = parse_pairs(argv)
        self.assertEqual(pairs["--dub"], str(self.source))
        self.assertEqual(pairs["--prompt"], "@prompt 文件.txt")
        self.assertEqual(pairs["--audio"], "generate")
        self.assertEqual(pairs["--models"], str(self.models))
        self.assertEqual(pairs["--checkpoint"], str(self.fl2va))
        self.assertEqual(pairs["--text-encoder"], str(self.text_enc))
        self.assertEqual(pairs["--video-vae"], str(self.video_vae))
        self.assertEqual(pairs["--audio-vae"], str(self.audio_vae))
        self.assertEqual(pairs["--tokenizer"], str(self.tok_dir))
        self.assertEqual(pairs["--ffmpeg"], self.ffmpeg)
        self.assertEqual(pairs["--ffprobe"], self.ffprobe)
        self.assertEqual(pairs["-o"], str(self.out))
        self.assertEqual(pairs["--steps"], "25")
        self.assertEqual(pairs["--sampler"], "euler")
        self.assertEqual(pairs["--shift"], "6/3")
        self.assertEqual(pairs["--cfg"], "1")
        self.assertEqual(pairs["--seed"], "42")
        self.assertNotIn("--prompt-neg", pairs)
        self.assertNotIn("--size", pairs)
        self.assertFalse(FORBIDDEN_DUB_FLAGS & set(argv))
        self.assertTrue(set(pairs) <= ALLOWED_DUB_FLAGS, set(pairs) - ALLOWED_DUB_FLAGS)
        self.assertIn(" ", pairs["--dub"])
        self.assertIn(" ", pairs["-o"])
        self.assertEqual(shlex.split(p["cmd_display"]), argv)
        eff = p["effective"]
        self.assertEqual(eff["rocm_workflow"], "Video Dub")
        self.assertEqual(eff["video_submode"], "dub")
        self.assertEqual(eff["size"], "640x360")
        self.assertEqual(eff["audio_arg"], "generate")
        self.assertIs(eff["video_dub"], True)
        self.assertIs(eff["video_dub_device_validated"], False)
        self.assertEqual(eff["dub_source"], str(self.source))
        self.assertIn("-c:v copy", p["vram_plan"]["summary"])
        self.assertIn("尚未实机验证", p["vram_plan"]["summary"])

    def test_capability_device_gate_and_route_isolation(self):
        old_doc = copy.deepcopy(self.doc)
        old_doc["capabilities"].pop("video_dub")
        p = self.plan(doc=old_doc)
        self.assertFalse(p["ok"])
        self.assertIn("rocm_dub_capability", self.conflict_ids(p))
        self.assertEqual(p["cmd"], [])
        self.assertEqual(p["cmd_display"], "")
        self.assertIn("video_dub", p["conflicts"][0]["message"])
        # The standard video route still compiles on the same legacy engine.
        std = self.plan(doc=old_doc, video_submode="standard", dub_video="")
        self.assertTrue(std["ok"], std["conflicts"])
        self.assertNotIn("--dub", std["cmd"])

        other_doc = copy.deepcopy(self.doc)
        other_doc["gpu_arch"] = "gfx1030"
        other_doc["capabilities"]["video_dub"] = True
        p2 = self.plan(doc=other_doc)
        self.assertFalse(p2["ok"])
        self.assertIn("rocm_dub_device", self.conflict_ids(p2))
        self.assertIn("gfx1100", next(c["message"] for c in p2["conflicts"] if c["id"] == "rocm_dub_device"))
        self.assertEqual(p2["cmd"], [])

        noarch_doc = copy.deepcopy(self.doc)
        noarch_doc["gpu_arch"] = ""
        p3 = self.plan(doc=noarch_doc)
        self.assertFalse(p3["ok"])
        self.assertIn("rocm_dub_device", self.conflict_ids(p3))

        validated_doc = copy.deepcopy(self.doc)
        validated_doc["capabilities"]["video_dub_device_validated"] = True
        pv = self.plan(doc=validated_doc)
        self.assertTrue(pv["ok"], pv["conflicts"])
        self.assertIs(pv["effective"]["video_dub_device_validated"], True)
        self.assertNotIn("尚未实机验证", pv["vram_plan"]["summary"])

    def test_cfg_neg_prompt_sampling_and_toggles(self):
        p = self.plan(cfg=2.0, prompt_neg="噪点", steps=12, shift="12/3", seed=-1)
        self.assertTrue(p["ok"], p["conflicts"])
        pairs, _ = parse_pairs(p["cmd"])
        self.assertEqual(pairs["--cfg"], "2")
        self.assertEqual(pairs["--prompt-neg"], "@negative.txt")
        self.assertEqual(pairs["--steps"], "12")
        self.assertEqual(pairs["--shift"], "12/3")
        self.assertEqual(pairs["--seed"], "-1")
        pneg = self.plan(cfg=2.5, prompt_neg="噪点", neg_arg="@neg 文件.txt")
        self.assertTrue(pneg["ok"], pneg["conflicts"])
        self.assertEqual(parse_pairs(pneg["cmd"])[0]["--prompt-neg"], "@neg 文件.txt")

        self.assertIn("rocm_dub_cfg", self.conflict_ids(self.plan(cfg=2.0)))
        self.assertIn("rocm_dub_cfg", self.conflict_ids(self.plan(cfg=1.0, prompt_neg="噪点")))
        self.assertIn("rocm_dub_cfg", self.conflict_ids(self.plan(cfg=0.5)))
        self.assertIn("rocm_dub_cfg", self.conflict_ids(self.plan(cfg=float("nan"))))
        self.assertIn("rocm_dub_steps", self.conflict_ids(self.plan(steps=-1)))
        self.assertIn("rocm_dub_steps", self.conflict_ids(self.plan(steps=1001)))
        self.assertIn("rocm_dub_shift", self.conflict_ids(self.plan(shift="6")))
        self.assertIn("rocm_dub_shift", self.conflict_ids(self.plan(shift="0/3")))
        self.assertIn("rocm_dub_seed", self.conflict_ids(self.plan(seed=-2)))
        self.assertIn("rocm_dub_format", self.conflict_ids(self.plan(crf=18)))
        self.assertIn("rocm_dub_format", self.conflict_ids(self.plan(pix_fmt="yuv444p")))
        self.assertIn("rocm_dub_format", self.conflict_ids(self.plan(dit_quant="int8")))
        self.assertIn("rocm_dub_format", self.conflict_ids(self.plan(vae_dec_quant="fp16")))

        pa = self.plan(attn_quant="bf16")
        self.assertTrue(pa["ok"], pa["conflicts"])
        self.assertEqual(parse_pairs(pa["cmd"])[0]["--quant"], "attn=bf16")
        self.assertIn("rocm_dub_attention", self.conflict_ids(self.plan(attn_quant="fp4")))

        for kwargs, cid in [
            (dict(rocm_video_preset="lightx-fast"), "rocm_dub_preset"),
            (dict(rocm_lightx_sol=True), "rocm_dub_preset"),
            (dict(rocm_vae_ck=True), "rocm_dub_preset"),
            (dict(rocm_lora_wmma=True), "rocm_dub_preset"),
            (dict(step_cache="tea"), "rocm_dub_step_cache"),
            (dict(step_cache="taylor"), "rocm_dub_step_cache"),
            (dict(step_cache_thresh=0.2), "rocm_dub_step_cache"),
            (dict(step_cache_alpha=-0.1), "rocm_dub_step_cache"),
            (dict(knots="1,0.5,0"), "rocm_dub_knots"),
            (dict(sampler="lcm"), "rocm_dub_sampler"),
            (dict(sampler="dpmpp_2m"), "rocm_dub_sampler"),
            (dict(spark_mode="on"), "rocm_dub_spark"),
            (dict(spark_tau=0.1), "rocm_dub_spark"),
            (dict(window_mode="manual"), "rocm_dub_window"),
            (dict(audio_mode="none"), "rocm_dub_audio"),
            (dict(audio_mode="forced"), "rocm_dub_audio"),
            (dict(audio_mode="auto"), "rocm_dub_audio"),
            (dict(audio_mode="custom_file", audio_file="/x.wav"), "rocm_dub_audio"),
            (dict(prompt="   "), "rocm_dub_prompt"),
        ]:
            p = self.plan(**kwargs)
            self.assertFalse(p["ok"], kwargs)
            self.assertIn(cid, self.conflict_ids(p), kwargs)
            self.assertFalse(FORBIDDEN_DUB_FLAGS & set(p["cmd"]), (kwargs, p["cmd"]))
            if p["cmd"]:
                self.assertTrue(set(parse_pairs(p["cmd"])[0]) <= ALLOWED_DUB_FLAGS, kwargs)

    def test_modifiers_and_pipeline_conflicts_are_readable(self):
        cases = [
            (dict(video_submode="extend", extend_clip="/x.mp4"), "rocm_dub_unsupported"),
            (dict(extend_clip="/x.mp4"), "rocm_dub_unsupported"),
            (dict(canvas_path="/x.mp4"), "rocm_dub_unsupported"),
            (dict(mask_path="/m.png"), "rocm_dub_unsupported"),
            (dict(facefix=True), "rocm_dub_unsupported"),
            (dict(ref_image="/r.png"), "rocm_dub_unsupported"),
            (dict(ref_items=["/r.png"]), "rocm_dub_unsupported"),
            (dict(first_frame="/f.png"), "rocm_dub_unsupported"),
            (dict(last_frame="/l.png"), "rocm_dub_unsupported"),
            (dict(shots=[{"prompt": "x"}]), "rocm_dub_unsupported"),
            (dict(refmods=["alice"]), "rocm_dub_unsupported"),
            (dict(controlnet="on"), "rocm_dub_unsupported"),
            (dict(dials=["x"]), "rocm_dub_unsupported"),
            (dict(upscaler="relayvsr"), "rocm_dub_unsupported"),
            (dict(latent_upscaler="on"), "rocm_dub_unsupported"),
            (dict(color_match="reinhard"), "rocm_dub_unsupported"),
            (dict(lora="pika_h3_flex_ref2va_v1_bf16.safetensors"), "rocm_dub_unsupported"),
            (dict(lora="auto_pika"), "rocm_dub_unsupported"),
            (dict(lora2="x.safetensors"), "rocm_dub_unsupported"),
            (dict(extra_loras=[{"file": "x", "strength": 1}]), "rocm_dub_unsupported"),
            (dict(lora_mode="branch"), "rocm_dub_unsupported"),
            (dict(dwd_adapter="dwd"), "rocm_dub_unsupported"),
            (dict(guidance="low"), "rocm_dub_unsupported"),
            (dict(slg="low"), "rocm_dub_unsupported"),
            (dict(ref_cache="auto"), "rocm_dub_unsupported"),
            (dict(ref_vlm_drop="on"), "rocm_dub_unsupported"),
            (dict(extra_args="--foo 1"), "rocm_dub_extra_args"),
        ]
        for kwargs, cid in cases:
            p = self.plan(**kwargs)
            self.assertFalse(p["ok"], kwargs)
            self.assertIn(cid, self.conflict_ids(p), (kwargs, p["conflicts"]))
            self.assertFalse(FORBIDDEN_DUB_FLAGS & set(p["cmd"]), (kwargs, p["cmd"]))

    def test_size_selection_and_device_flags(self):
        p = self.plan(aspect="custom", size="640x352")
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(parse_pairs(p["cmd"])[0]["--size"], "640x352")
        for bad in ("100x100", "641x352", "4096x4128", "640x", "abc"):
            pb = self.plan(aspect="custom", size=bad)
            self.assertIn("rocm_dub_size", self.conflict_ids(pb), bad)
        ignored = self.plan(aspect="16:9", size="640x352")
        self.assertTrue(ignored["ok"], ignored["conflicts"])
        self.assertNotIn("--size", parse_pairs(ignored["cmd"])[0])

        doc_dev = copy.deepcopy(self.doc)
        doc_dev["gpu_device"] = 1
        doc_dev["gpu_count"] = 2
        pd = self.plan(doc=doc_dev)
        self.assertTrue(pd["ok"], pd["conflicts"])
        self.assertEqual(parse_pairs(pd["cmd"])[0]["--device"], "1")
        self.assertNotIn("--device", parse_pairs(p["cmd"])[0])

    def test_source_output_and_model_conflicts(self):
        self.assertIn("rocm_dub_source", self.conflict_ids(self.plan(dub_video="")))
        self.assertIn("rocm_dub_source", self.conflict_ids(self.plan(dub_video="/no/such/file.mp4")))
        avi = self.root / "x.avi"
        avi.write_bytes(b"x")
        self.assertIn("rocm_dub_source_format", self.conflict_ids(self.plan(dub_video=str(avi))))
        self.assertIn("rocm_dub_source_format", self.conflict_ids(self.plan(probe_meta={"probed": False})))

        placeholder = self.plan(dub_video="<dub_video>", preview=True)
        self.assertTrue(placeholder["ok"], placeholder["conflicts"])
        self.assertEqual(parse_pairs(placeholder["cmd"])[0]["--dub"], "<dub_video>")
        self.assertIn("rocm_dub_source", self.conflict_ids(self.plan(dub_video="<dub_video>", preview=False)))

        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "exists.mp4"
            existing.write_bytes(b"x")
            self.assertIn("rocm_dub_output", self.conflict_ids(self.plan(out=existing)))
            self.assertIn("rocm_dub_output", self.conflict_ids(self.plan(out=Path(tmp) / "out.avi")))
            self.assertIn("rocm_dub_output", self.conflict_ids(self.plan(out=Path(tmp) / "missing" / "out.mp4")))

        self.assertIn("rocm_dub_models_dir", self.conflict_ids(
            self.plan(cfg_doc=dict(self.cfg, models_dir=""))))

        scan_no_dit = copy.deepcopy(self.scan)
        scan_no_dit["available_dit"] = [d for d in scan_no_dit["available_dit"] if d["role"] == "remake_swap"]
        self.assertIn("rocm_dub_checkpoint", self.conflict_ids(self.plan(scan=scan_no_dit)))
        self.assertIn("rocm_dub_checkpoint", self.conflict_ids(
            self.plan(checkpoint="viggle-remake-swap-int4.safetensors")))
        self.assertIn("rocm_dub_checkpoint", self.conflict_ids(
            self.plan(checkpoint="qwen3vl_int4.safetensors")))
        pref = self.plan(checkpoint="minimax-h3-ref2va-int4.safetensors")
        self.assertTrue(pref["ok"], pref["conflicts"])
        self.assertEqual(parse_pairs(pref["cmd"])[0]["--checkpoint"], str(self.ref2va))
        self.assertEqual(pref["effective"]["ckpt_role"], "ref2va")

        self.assertIn("rocm_dub_text", self.conflict_ids(
            self.plan(text_encoder="qwen3vl_int4.safetensors")))
        scan_no_te = copy.deepcopy(self.scan)
        scan_no_te["available_text_encoders"] = []
        self.assertIn("rocm_dub_text", self.conflict_ids(self.plan(scan=scan_no_te)))

        scan_no_vv = copy.deepcopy(self.scan)
        scan_no_vv["catalog"][0]["installed"] = False
        self.assertIn("rocm_dub_video_vae", self.conflict_ids(self.plan(scan=scan_no_vv)))
        scan_no_av = copy.deepcopy(self.scan)
        scan_no_av["catalog"][1]["installed"] = False
        self.assertIn("rocm_dub_audio_vae", self.conflict_ids(self.plan(scan=scan_no_av)))

        scan_no_tok = copy.deepcopy(self.scan)
        scan_no_tok.pop("qwen_tokenizer_dir")
        empty_models = self.root / "空 模型"
        empty_models.mkdir()
        with patch.dict("os.environ", {"TELA_TOKENIZER": ""}, clear=False):
            self.assertIn("rocm_dub_tokenizer", self.conflict_ids(
                self.plan(cfg_doc=dict(self.cfg, models_dir=str(empty_models)), scan=scan_no_tok)))

        self.assertIn("rocm_dub_ffmpeg", self.conflict_ids(
            self.plan(tools={"ffmpeg": None, "ffprobe": self.ffprobe})))
        self.assertIn("rocm_dub_ffprobe", self.conflict_ids(
            self.plan(tools={"ffmpeg": self.ffmpeg, "ffprobe": None})))
        self.assertIn("rocm_dub_ffmpeg", self.conflict_ids(self.plan(tools="none")))

    def test_preview_uses_placeholders_and_readiness_is_derived_from_conflicts(self):
        p = self.plan(preview=True, prompt_arg="@prompt.txt", out=Path("outputs/videos/preview.mp4"))
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(parse_pairs(p["cmd"])[0]["--prompt"], "@prompt.txt")
        self.assertEqual(parse_pairs(p["cmd"])[0]["-o"], "outputs/videos/preview.mp4")
        # readiness treats every hard L0 conflict as blocking, including dub gates
        old_doc = copy.deepcopy(self.doc)
        old_doc["capabilities"].pop("video_dub")
        blocked = self.plan(doc=old_doc, preview=True, out=Path("outputs/videos/preview_dub_unit.mp4"))
        ready = studio._plan_readiness(blocked, "video")
        self.assertFalse(ready["ready"])
        self.assertTrue(any("video_dub" in r for r in ready["reasons"]))


if __name__ == "__main__":
    unittest.main()
