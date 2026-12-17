"""ROCm Video Extend compiler, capability gate and real FFmpeg/ffprobe prefix tests.

Pure offline unit tests: no GPU, model, network or user configuration is used.
Synthetic prefixes are generated with the local FFmpeg/ffprobe binaries.
"""
import copy
import json
import math
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import app as studio
from studio.compilers import rocm_pipelines as rp

# Exact fields emitted by tela-hip doctor.capabilities.video_extend (tela-rocm-rust c018bcb).
VE = {
    "supported": True,
    "cli": "render --extend",
    "spec": "<path>[:<frames>][:at=<idx>][:no-audio]",
    "default_enabled": False,
    "soft": False,
    "rejected_modifiers": [":soft"],
    "at_range": "[-frames, frames]",
    "minimum_prefix_frames": 5,
    "continuous_context": True,
    "audio_context_modes": ["generate", "generate+no-audio", "none"],
    "device_validated": False,
}

# Flags the Rust `tela render --extend` parser accepts for extend jobs.
EXTEND_ALLOWED_FLAGS = {
    "--models", "--checkpoint", "--text-encoder", "--video-vae", "--audio-vae",
    "--tokenizer",
    "--size", "--frames", "--audio", "--sampler", "--steps", "--shift", "--cfg",
    "--seed", "--crf", "--pix-fmt", "--ffmpeg", "--ffprobe", "--prompt",
    "--prompt-neg", "--quant", "--extend", "--preview", "--vram-budget",
    "--ram-budget", "--device", "-o",
}
EXTEND_FORBIDDEN_FLAGS = {
    "--dub", "--first-frame", "--last-frame", "--ref", "--lora", "--video-preset",
    "--step-cache", "--step-cache-thresh", "--step-cache-alpha", "--knots",
    "--canvas", "--mask", "--upscaler", "--latent-upscaler", "--spark",
    "--window-frames", "--cuda-graph",
}


def validate_rocm_extend_argv(argv):
    """Mirror the Rust `video::parse` flag contract for `render --extend` jobs."""
    assert argv[1] == "render", argv
    args = argv[2:]
    assert len(args) % 2 == 0, args
    flags = {}
    i = 0
    while i < len(args):
        flag, val = args[i], args[i + 1]
        assert flag in EXTEND_ALLOWED_FLAGS, f"unsupported extend flag {flag}"
        assert flag not in EXTEND_FORBIDDEN_FLAGS, flag
        assert not val.startswith("--"), (flag, val)
        if flag != "--quant":
            assert flag not in flags, f"duplicate {flag}"
        flags[flag] = val
        i += 2
    for required in ("--checkpoint", "--text-encoder", "--video-vae", "--size",
                     "--frames", "--audio", "--sampler", "--steps", "--shift",
                     "--cfg", "--seed", "--crf", "--pix-fmt", "--ffmpeg",
                     "--ffprobe", "--prompt", "--extend", "-o"):
        assert required in flags, f"missing {required}"
    assert flags["--sampler"] == "euler", flags["--sampler"]
    assert flags["--audio"] in ("generate", "none")
    assert int(flags["--frames"]) >= 2
    return flags


class RocmVideoExtendTests(unittest.TestCase):
    @staticmethod
    def _media_tool(name):
        found = shutil.which(name)
        if found:
            return found
        home = Path.home() / ".local/state/tela-rocm-rust/studio-media-tools/node_modules"
        pkg = "@ffmpeg-installer/linux-x64" if name == "ffmpeg" else "@ffprobe-installer/linux-x64"
        cand = home / pkg / name
        return str(cand) if cand.is_file() else ""

    def setUp(self):
        self.ffmpeg, self.ffprobe = self._media_tool("ffmpeg"), self._media_tool("ffprobe")
        if not self.ffmpeg or not self.ffprobe:
            self.skipTest("real ffmpeg/ffprobe not available")
        self._tmp = tempfile.TemporaryDirectory(prefix="rocm extend unit-")
        self.root = Path(self._tmp.name)
        self.sources = self.root / "sources with space"
        self.sources.mkdir()
        self.audio_clip = self.sources / "前续 clip:take 1.mp4"
        self.silent_clip = self.sources / "silent clip.mp4"
        self.short_clip = self.sources / "short five frames.mp4"
        self.short_audio_clip = self.sources / "short audio.mp4"
        self.modifier_name_clip = self.sources / "clip:at=3.mp4"
        self._make_clip(self.audio_clip, 320, 180, video_dur=2.0, audio_dur=2.0)
        self._make_clip(self.silent_clip, 320, 180, video_dur=2.0, audio_dur=0.0)
        self._make_clip(self.short_clip, 320, 180, video_dur=5 / 24, audio_dur=0.0)
        self._make_clip(self.short_audio_clip, 320, 180, video_dur=2.0, audio_dur=0.2)
        shutil.copyfile(self.audio_clip, self.modifier_name_clip)
        self.assertEqual(self._probe(self.audio_clip)["frames"], 48)
        self.assertEqual(self._probe(self.silent_clip)["frames"], 48)
        self.assertEqual(self._probe(self.short_clip)["frames"], 5)
        self.doc = dict(
            backend="rocm", hip_device_ok=True, gpu_count=1, gpu_device=0,
            vram_total_gb=16, gpu_arch="gfx1100",
            capabilities=dict(
                video=True, text_to_video=True, video_audio=True,
                video_attention=["bf16", "bf16-wmma", "ck-int8-tiled", "ck-sol-tiled"],
                video_vae_attention=["original", "ck-int8"],
                video_extend=copy.deepcopy(VE),
            ),
        )
        self.tok_dir = self.root / "模型 目录" / "text_encoders" / "qwen25_tokenizer"
        self.tok_dir.mkdir(parents=True)
        (self.tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
        (self.tok_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        self.scan = dict(
            available_dit=[
                dict(filename="ref2va", role="ref2va", precision="int4", rocm_video_int4=True),
                dict(filename="fl2va", role="fl2va", precision="int4", rocm_video_int4=True,
                     abs_path="models/视频 fl2va.safetensors"),
            ],
            available_text_encoders=[dict(filename="wrong", precision="w4a8"),
                                     dict(filename="int8 te", precision="int8")],
            catalog=[dict(id="video_vae_int8", installed=True, abs_path="vae/video_int8.safetensors"),
                     dict(id="audio_vae_fp32", installed=True, abs_path="vae/audio_fp32.safetensors")],
            qwen_tokenizer_dir=str(self.tok_dir),
        )
        self.cfg = dict(models_dir="models", text_quant="auto", comfyui_fallback=False)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_clip(self, path, width, height, *, video_dur, audio_dur):
        cmd = [self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
               "-f", "lavfi", "-i", f"testsrc=size={width}x{height}:rate=24:duration={video_dur:.6f}"]
        if audio_dur > 0:
            cmd += ["-f", "lavfi", "-i",
                    f"sine=frequency=440:sample_rate=44100:duration={audio_dur:.6f}"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
        if audio_dur > 0:
            cmd += ["-c:a", "aac"]
        cmd += ["-t", f"{video_dur:.6f}", str(path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def _probe(self, path):
        out = subprocess.run([self.ffprobe, "-v", "error", "-print_format", "json",
                              "-show_streams", "-show_format", str(path)],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        data = json.loads(out.stdout or "{}")
        streams = data.get("streams", [])
        v = next((s for s in streams if s.get("codec_type") == "video"), {})
        a = next((s for s in streams if s.get("codec_type") == "audio"), {})
        return {"width": int(v.get("width") or 0), "height": int(v.get("height") or 0),
                "frames": int(v.get("nb_frames") or 0), "has_audio": bool(a),
                "audio_duration": float(a.get("duration") or 0.0)}

    def plan(self, doc=None, *, preview=False, **kwargs):
        data = dict(prompt="继续这只猫的动作", aspect="custom", size="256x256", seconds=1,
                    seed=12345, video_submode="extend", extend_clip=str(self.audio_clip))
        req = studio.VideoGenReq(**(data | kwargs))
        with patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda n: self.ffmpeg if n == "ffmpeg" else self.ffprobe if n == "ffprobe" else None):
            return studio.compile_video_plan(
                req, self.cfg, doc if doc is not None else self.doc,
                out_path_str="outputs/videos/extend out.mp4", prompt_arg="@prompt.txt",
                is_preview=preview)

    @staticmethod
    def _ids(plan):
        return [c["id"] for c in plan["conflicts"]]

    def _assert_rejected(self, plan, cid):
        self.assertFalse(plan["ok"], plan.get("conflicts"))
        self.assertIn(cid, self._ids(plan), plan["conflicts"])
        self.assertEqual(plan["cmd"], [])
        self.assertEqual(plan["cmd_display"], "")
        self.assertTrue(plan["conflicts"])
        self.assertTrue(plan["conflicts"][0]["message"].strip())

    def test_capability_gate_requires_declared_gfx1100_extend_contract(self):
        self.assertIsNotNone(rp._rocm_video_extend_capability(self.doc))
        self.assertIs(rp._rocm_video_extend_capability(self.doc), self.doc["capabilities"]["video_extend"])
        self.assertEqual(rp._rocm_video_extend_reason(self.doc), "")
        self.assertFalse(rp._rocm_video_extend_soft_supported(VE))

        # Old engine: no video_extend object.
        old = copy.deepcopy(self.doc)
        del old["capabilities"]["video_extend"]
        p = self.plan(old)
        self._assert_rejected(p, "rocm_video_extend_capability")
        self.assertIn("capabilities.video_extend", p["conflicts"][0]["message"])

        # Declared unavailable.
        off = copy.deepcopy(self.doc)
        off["capabilities"]["video_extend"]["supported"] = False
        p = self.plan(off)
        self._assert_rejected(p, "rocm_video_extend_capability")
        self.assertIn("supported", p["conflicts"][0]["message"])

        # Different CLI contract.
        cli = copy.deepcopy(self.doc)
        cli["capabilities"]["video_extend"]["cli"] = "render --dub"
        p = self.plan(cli)
        self._assert_rejected(p, "rocm_video_extend_capability")
        self.assertIn("video_extend.cli", p["conflicts"][0]["message"])

        # Non-gfx1100 device disables extend even when the contract exists.
        for arch in ("gfx1030", "gfx906", ""):
            bad = copy.deepcopy(self.doc)
            bad["gpu_arch"] = arch
            p = self.plan(bad)
            self._assert_rejected(p, "rocm_video_extend_capability")
            self.assertIn("gfx1100", p["conflicts"][0]["message"])

        # Non-ROCm backend never claims ROCm extend.
        cuda = copy.deepcopy(self.doc)
        cuda["backend"] = "cuda"
        self.assertIsNone(rp._rocm_video_extend_capability(cuda))
        self.assertIn("不是 ROCm", rp._rocm_video_extend_reason(cuda))

        # Device validation and default_enabled stay false; never promoted.
        p = self.plan(extend_no_audio=True)
        self.assertTrue(p["ok"], p["conflicts"])
        ext = p["effective"]["extend"]
        self.assertFalse(ext["device_validated"])
        self.assertFalse(ext["default_enabled"])
        self.assertFalse(ext["soft_supported"])
        self.assertFalse(p["effective"]["extend_device_validated"])
        self.assertFalse(p["effective"]["extend_default_enabled"])
        self.assertIn("实机未验证", p["vram_plan"]["summary"])
        # A contract that claims device_validated=true would be passed through verbatim.
        validated = copy.deepcopy(self.doc)
        validated["capabilities"]["video_extend"].update(device_validated=True, default_enabled=True)
        p2 = self.plan(validated, extend_no_audio=True)
        self.assertTrue(p2["ok"], p2["conflicts"])
        self.assertTrue(p2["effective"]["extend"]["device_validated"])
        self.assertTrue(p2["effective"]["extend"]["default_enabled"])

    def test_argv_contract_and_canonical_extend_spec(self):
        p = self.plan()
        self.assertTrue(p["ok"], p["conflicts"])
        flags = validate_rocm_extend_argv(p["cmd"])
        self.assertEqual(p["cmd"][1], "render")
        self.assertEqual(flags["--size"], "256x256")
        self.assertEqual(flags["--frames"], "24")
        self.assertEqual(flags["--audio"], "generate")
        self.assertEqual(flags["--steps"], "25")
        self.assertEqual(flags["--shift"], "6/3")
        self.assertEqual(flags["--cfg"], "1")
        self.assertEqual(flags["--seed"], "12345")
        self.assertEqual(flags["--crf"], "16")
        self.assertEqual(flags["--pix-fmt"], "yuv420p")
        self.assertEqual(flags["--ffmpeg"], self.ffmpeg)
        self.assertEqual(flags["--ffprobe"], self.ffprobe)
        self.assertEqual(flags["--prompt"], "@prompt.txt")
        self.assertEqual(flags["--checkpoint"], "models/视频 fl2va.safetensors")
        self.assertEqual(flags["--text-encoder"], "int8 te")
        self.assertEqual(flags["--video-vae"], "vae/video_int8.safetensors")
        self.assertEqual(flags["--audio-vae"], "vae/audio_fp32.safetensors")
        self.assertEqual(flags["--tokenizer"], str(self.tok_dir))
        self.assertIn(" ", flags["--tokenizer"])
        self.assertEqual(flags["-o"], "outputs/videos/extend out.mp4")
        self.assertEqual(flags["--extend"], str(self.audio_clip))
        for forbidden in EXTEND_FORBIDDEN_FLAGS | {"--video-preset", "--step-cache"}:
            self.assertNotIn(forbidden, p["cmd"])
        self.assertNotIn("--dub", p["cmd"])
        # Path with spaces and a colon survives untouched as the leading spec path.
        self.assertTrue(flags["--extend"].startswith(str(self.audio_clip)))

        # Canonical modifier order: :<frames> :at=<idx> :no-audio
        explicit = self.plan(extend_frames=22, extend_at=-3, extend_no_audio=True)
        self.assertTrue(explicit["ok"], explicit["conflicts"])
        f2 = validate_rocm_extend_argv(explicit["cmd"])
        self.assertEqual(f2["--extend"], f"{self.audio_clip}:22:at=-3:no-audio")
        self.assertEqual(f2["--audio"], "generate")
        self.assertIn("--audio-vae", f2)
        self.assertEqual(rp._rocm_extend_parse_spec(f2["--extend"])["path"], str(self.audio_clip))

        # at=0 and explicit 0 frames stay canonical (0 frames means auto).
        zero = self.plan(extend_frames=0, extend_at=0, extend_no_audio=True)
        self.assertTrue(zero["ok"], zero["conflicts"])
        f3 = validate_rocm_extend_argv(zero["cmd"])
        self.assertEqual(f3["--extend"], f"{self.audio_clip}:at=0:no-audio")

    def test_paths_with_spaces_colons_and_modifier_safety(self):
        # Mirror tela-core ExtendSpec::parse tests.
        bare = rp._rocm_extend_parse_spec("/clips/前续 clip.mp4")
        self.assertEqual((bare["path"], bare["frames"], bare["at"], bare["no_audio"], bare["soft"]),
                         ("/clips/前续 clip.mp4", 0, None, False, False))
        drive = rp._rocm_extend_parse_spec(r"D:\clips\before clip.mp4")
        self.assertEqual(drive["path"], r"D:\clips\before clip.mp4")
        spec = rp._rocm_extend_parse_spec(r"/clips/before:take 1.mp4:22:at=-39:no-audio")
        self.assertEqual(spec, {"path": "/clips/before:take 1.mp4", "frames": 22, "at": -39,
                                "no_audio": True, "soft": False})
        self.assertEqual(rp._rocm_video_extend_spec("/clips/before:take 1.mp4", frames=22, at=-39, no_audio=True),
                         "/clips/before:take 1.mp4:22:at=-39:no-audio")
        reordered = rp._rocm_extend_parse_spec(r"C:\clips\x.mp4:no-audio:at=-3:24")
        self.assertEqual((reordered["path"], reordered["frames"], reordered["at"], reordered["no_audio"]),
                         (r"C:\clips\x.mp4", 24, -3, True))
        self.assertEqual(rp._rocm_extend_parse_spec("clip.mp4:0")["frames"], 0)
        soft = rp._rocm_extend_parse_spec("clip.mp4:soft")
        self.assertTrue(soft["soft"])
        self.assertEqual(soft["path"], "clip.mp4")
        for bad in ("", "clip.mp4:soft:soft", "clip.mp4:no-audio:no-audio", "clip.mp4:at=1:at=2",
                    "clip.mp4:22:24", "clip.mp4:-3", "clip.mp4:", "clip.mp4:at=", "clip.mp4:at=1_0",
                    "clip.mp4:at=٣", "clip.mp4:٢٢", "clip.mp4:bogus", "   "):
            with self.assertRaises(ValueError, msg=bad):
                rp._rocm_extend_parse_spec(bad)

        # Real colon path compiles and round-trips.
        p = self.plan(extend_clip=str(self.audio_clip), extend_no_audio=True)
        self.assertTrue(p["ok"], p["conflicts"])
        flags = validate_rocm_extend_argv(p["cmd"])
        self.assertEqual(flags["--extend"], f"{self.audio_clip}:no-audio")
        self.assertEqual(rp._rocm_extend_parse_spec(flags["--extend"])["path"], str(self.audio_clip))

        # A real file whose name contains a modifier-looking colon is rejected readably.
        p = self.plan(extend_clip=str(self.modifier_name_clip), extend_no_audio=True)
        self._assert_rejected(p, "rocm_video_extend_clip")
        self.assertIn("冒号", p["conflicts"][0]["message"])

        for bad_path in ("--evil.mp4", str(self.sources / "missing.mp4"),
                         str(self.sources / "clip.txt"), str(self.sources / "noext")):
            if bad_path.endswith("clip.txt") or bad_path.endswith("noext"):
                (self.sources / Path(bad_path).name).write_text("x", encoding="utf-8")
            p = self.plan(extend_clip=bad_path, extend_no_audio=True)
            self.assertFalse(p["ok"], bad_path)
            self.assertEqual(p["cmd"], [])
            self.assertTrue(any(c["id"].startswith("rocm_video_extend_clip") for c in p["conflicts"]), p["conflicts"])

    def test_missing_tokenizer_blocks_with_readable_conflict_and_empty_cmd(self):
        old_scan, old_cfg = self.scan, self.cfg
        empty_models = self.root / "empty models 目录"
        empty_models.mkdir()
        scan = copy.deepcopy(old_scan)
        scan.pop("qwen_tokenizer_dir", None)
        try:
            self.scan = scan
            self.cfg = dict(old_cfg, models_dir=str(empty_models))
            with patch.dict(os.environ, {"TELA_TOKENIZER": ""}, clear=False):
                p = self.plan(extend_no_audio=True)
        finally:
            self.scan, self.cfg = old_scan, old_cfg
        self.assertFalse(p["ok"])
        self.assertEqual(p["cmd"], [])
        self.assertEqual(p["cmd_display"], "")
        self.assertIn("rocm_video_extend_tokenizer", self._ids(p))
        msg = " ".join(c["message"] for c in p["conflicts"])
        self.assertIn("models/text_encoders/qwen25_tokenizer", msg)
        self.assertIn("TELA_TOKENIZER", msg)

    def test_context_frames_auto_explicit_and_at_boundaries(self):
        # P=48, N=24 -> G=39; auto K=min(P,G) aligned down to 5+17k = 39.
        p = self.plan(extend_no_audio=True)
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(p["effective"]["extend"]["prefix_frames"], 48)
        self.assertEqual(p["effective"]["extend"]["context_frames"], 39)
        self.assertEqual(p["effective"]["extend"]["sampling_frames"], 39)
        self.assertEqual(p["effective"]["extend"]["delivery_frames"], 24)

        # Explicit K accepts non-grid values in [5, P].
        for k, cx_range in ((5, [43, 48]), (22, [26, 48]), (39, [9, 48]), (48, [0, 48])):
            p = self.plan(extend_frames=k, extend_no_audio=True)
            self.assertTrue(p["ok"], (k, p["conflicts"]))
            ext = p["effective"]["extend"]
            self.assertEqual(ext["context_frames"], k)
            self.assertEqual(ext["context_source_range"], cx_range)
            self.assertEqual(validate_rocm_extend_argv(p["cmd"])["--extend"],
                             f"{self.audio_clip}:{k}:no-audio")
        for k, cid in ((4, "rocm_video_extend_frames"), (-2, "rocm_video_extend_frames"),
                       (49, "rocm_video_extend_frames")):
            p = self.plan(extend_frames=k, extend_no_audio=True)
            self._assert_rejected(p, cid)
            self.assertIn("锚定帧数", p["conflicts"][0]["message"])

        # :at range is [-N, N] inclusive on the delivered frame count.
        for at in (-24, -1, 0, 1, 24):
            p = self.plan(extend_at=at, extend_frames=22, extend_no_audio=True)
            self.assertTrue(p["ok"], (at, p["conflicts"]))
            ext = p["effective"]["extend"]
            expected_end = at if at >= 0 else 24 + at
            self.assertEqual(ext["context_end"], expected_end)
            self.assertEqual(ext["context_timeline_range"], [expected_end - 22, expected_end])
        for at in (-25, 25):
            p = self.plan(extend_at=at, extend_no_audio=True)
            self._assert_rejected(p, "rocm_video_extend_at")
            self.assertIn("[-N, N]", p["conflicts"][0]["message"])

        # Short 5-frame prefix: auto K=5 and explicit K>5 rejected for lack of prefix.
        p = self.plan(extend_clip=str(self.short_clip), extend_no_audio=True)
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(p["effective"]["extend"]["prefix_frames"], 5)
        self.assertEqual(p["effective"]["extend"]["context_frames"], 5)
        p = self.plan(extend_clip=str(self.short_clip), extend_no_audio=True, extend_frames=6)
        self._assert_rejected(p, "rocm_video_extend_frames")
        self.assertIn("5", p["conflicts"][0]["message"])
        # Target 2 delivered frames still needs a 5-frame sampling grid/prefix.
        p = self.plan(seconds=2 / 24, extend_no_audio=True)
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(p["effective"]["extend"]["delivery_frames"], 2)
        self.assertEqual(p["effective"]["extend"]["sampling_frames"], 5)
        self.assertEqual(p["effective"]["extend"]["context_frames"], 5)
        p = self.plan(seconds=1 / 24, extend_no_audio=True)
        self._assert_rejected(p, "rocm_video_extend_frames")
        self.assertIn("至少为 2 帧", p["conflicts"][0]["message"])

    def test_audio_context_silent_noaudio_and_none(self):
        # Soundful prefix: generate keeps audio context on by default.
        p = self.plan()
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertTrue(p["effective"]["extend"]["audio_context"])
        self.assertEqual(validate_rocm_extend_argv(p["cmd"])["--audio"], "generate")
        self.assertIn("--audio-vae", p["cmd"])

        # :no-audio keeps --audio generate but disables source audio context.
        p = self.plan(extend_no_audio=True)
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertFalse(p["effective"]["extend"]["audio_context"])
        flags = validate_rocm_extend_argv(p["cmd"])
        self.assertEqual(flags["--audio"], "generate")
        self.assertTrue(flags["--extend"].endswith(":no-audio"))

        # Silent prefix: needs :no-audio or --audio none; never silently drops audio.
        p = self.plan(extend_clip=str(self.silent_clip))
        self._assert_rejected(p, "rocm_video_extend_audio_missing")
        self.assertIn(":no-audio", p["conflicts"][0]["message"])
        for kw in (dict(extend_no_audio=True), dict(audio_mode="none"),
                   dict(extend_no_audio=True, audio_mode="none")):
            p = self.plan(extend_clip=str(self.silent_clip), **kw)
            self.assertTrue(p["ok"], (kw, p["conflicts"]))
            flags = validate_rocm_extend_argv(p["cmd"])
            want_audio = "none" if kw.get("audio_mode") == "none" else "generate"
            self.assertEqual(flags["--audio"], want_audio, kw)
            self.assertEqual("--audio-vae" in flags, want_audio == "generate", kw)
            self.assertEqual(p["effective"]["extend"]["audio_output"], want_audio == "generate", kw)

        # Soundful prefix with --audio none also skips prefix audio context and output audio.
        p = self.plan(audio_mode="none")
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(validate_rocm_extend_argv(p["cmd"])["--audio"], "none")
        self.assertNotIn("--audio-vae", p["cmd"])
        self.assertFalse(p["effective"]["extend"]["audio_context"])
        self.assertNotIn(":no-audio", validate_rocm_extend_argv(p["cmd"])["--extend"])

    def test_audio_sync_channels_rate_short_and_missing_stream(self):
        original = rp._rocm_extend_probe_streams

        def with_streams(**overrides):
            base = {"has_audio": True, "video_start": 0.0, "audio_start": 0.0,
                    "audio_channels": 1, "audio_rate": 44100, "audio_duration": 2.0}
            base.update(overrides)
            return patch.object(rp, "_rocm_extend_probe_streams", return_value=base)

        # Exactly 1 ms is accepted; over 1 ms is rejected.
        with with_streams(audio_start=0.001):
            p = self.plan()
            self.assertTrue(p["ok"], p["conflicts"])
        with with_streams(audio_start=0.0011):
            p = self.plan()
            self._assert_rejected(p, "rocm_video_extend_audio_sync")
            self.assertIn("ms", p["conflicts"][0]["message"])
        with with_streams(video_start=None):
            p = self.plan()
            self._assert_rejected(p, "rocm_video_extend_audio_sync")
            self.assertIn("起始时间戳", p["conflicts"][0]["message"])
        with with_streams(audio_channels=6):
            p = self.plan()
            self._assert_rejected(p, "rocm_video_extend_audio_format")
            self.assertIn("声道", p["conflicts"][0]["message"])
        with with_streams(audio_rate=0):
            p = self.plan()
            self._assert_rejected(p, "rocm_video_extend_audio_format")
        with with_streams(audio_duration=0.5):
            p = self.plan()
            self._assert_rejected(p, "rocm_video_extend_audio_short")
        with patch.object(rp, "_rocm_extend_probe_streams", return_value={}):
            p = self.plan()
            self._assert_rejected(p, "rocm_video_extend_clip_probe")
        # Context audio below one 25 ms step (K=5 on a 5-frame prefix has 6400+ samples; test K=5 on
        # a 5-frame prefix with a synthetic P=5? use short prefix audio window of 5 frames >= 800).
        # Real short-audio clip (0.2 s audio, 2 s video) is rejected by the duration check.
        p = self.plan(extend_clip=str(self.short_audio_clip))
        self._assert_rejected(p, "rocm_video_extend_audio_short")
        self.assertIn(":no-audio", p["conflicts"][0]["message"])
        # ...and the same clip passes with :no-audio or --audio none.
        p = self.plan(extend_clip=str(self.short_audio_clip), extend_no_audio=True)
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertIs(rp._rocm_extend_probe_streams, original)

    def test_unsupported_modifiers_mutual_exclusions_and_readable_rejections(self):
        cases = [
            (dict(extend_soft=True), "rocm_video_extend_soft", ":soft"),
            (dict(video_submode="dub", dub_video=str(self.audio_clip)), "rocm_video_extend_dub_mutex", "--dub"),
            (dict(video_submode="dub"), "rocm_video_extend_dub_mutex", "--dub"),
            (dict(first_frame="a.png"), "rocm_video_extend_input_mutex", "--ref"),
            (dict(last_frame="a.png"), "rocm_video_extend_input_mutex", "--ref"),
            (dict(ref_image="a.png"), "rocm_video_extend_input_mutex", "--ref"),
            (dict(ref_items=["a.png"]), "rocm_video_extend_input_mutex", "--ref"),
            (dict(refmods=["mod"]), "rocm_video_extend_input_mutex", "--ref"),
            (dict(canvas_path=str(self.audio_clip)), "rocm_video_extend_inpaint_mutex", "--canvas"),
            (dict(mask_path="m.png"), "rocm_video_extend_inpaint_mutex", "--canvas"),
            (dict(facefix=True), "rocm_video_extend_inpaint_mutex", "--canvas"),
            (dict(video_submode="inpaint"), "rocm_video_extend_inpaint_mutex", "--canvas"),
            (dict(shots=[{"prompt": "x"}]), "rocm_video_extend_shots_mutex", "故事板"),
            (dict(video_submode="shots"), "rocm_video_extend_shots_mutex", "故事板"),
            (dict(lora="turbo.safetensors"), "rocm_video_extend_lora_mutex", "--lora"),
            (dict(rocm_lightx_sol=True), "rocm_video_extend_lora_mutex", "--lora"),
            (dict(rocm_lora_wmma=True), "rocm_video_extend_lora_mutex", "--lora"),
            (dict(lora2="l2.safetensors"), "rocm_video_extend_adapter_mutex", "LoRA"),
            (dict(extra_loras=[{"path": "x"}]), "rocm_video_extend_adapter_mutex", "LoRA"),
            (dict(dwd_adapter="dwd.safetensors"), "rocm_video_extend_adapter_mutex", "DWD"),
            (dict(dials=["d"]), "rocm_video_extend_adapter_mutex", "Dial"),
            (dict(controlnet="canny"), "rocm_video_extend_adapter_mutex", "ControlNet"),
            (dict(control_media=str(self.audio_clip)), "rocm_video_extend_adapter_mutex", "控制素材"),
            (dict(rocm_video_preset="czx15"), "rocm_video_extend_preset_mutex", "--video-preset"),
            (dict(rocm_video_preset="lightx-fast"), "rocm_video_extend_preset_mutex", "--video-preset"),
            (dict(step_cache="tea"), "rocm_video_extend_step_cache_mutex", "--step-cache"),
            (dict(step_cache="taylor"), "rocm_video_extend_step_cache_mutex", "--step-cache"),
            (dict(step_cache_thresh=0.15), "rocm_video_extend_step_cache_mutex", "--step-cache"),
            (dict(step_cache_alpha=-0.1), "rocm_video_extend_step_cache_mutex", "--step-cache"),
            (dict(upscaler="relayvsr"), "rocm_video_extend_post_mutex", "超分"),
            (dict(latent_upscaler="x2"), "rocm_video_extend_post_mutex", "超分"),
            (dict(color_match="reinhard"), "rocm_video_extend_post_mutex", "调色"),
            (dict(audio_mode="forced"), "rocm_video_extend_audio", "forced"),
            (dict(audio_mode="custom_file", audio_file=str(self.audio_clip)), "rocm_video_extend_audio", "外挂音频"),
            (dict(audio_file=str(self.audio_clip)), "rocm_video_extend_audio", "外挂音频"),
            (dict(extra_args="--foo bar"), "rocm_video_extra", "表单参数"),
            (dict(sampler="lcm"), "rocm_video_sampling", "Euler"),
            (dict(knots="1,2,3"), "rocm_video_sampling", "Sigmas"),
            (dict(spark_mode="on"), "rocm_video_sampling", "Spark"),
            (dict(window_mode="manual"), "rocm_video_sampling", "分窗"),
            (dict(prompt="a || b"), "rocm_video_sampling", "||"),
            (dict(attn_quant="int8"), "rocm_video_attention", "注意力"),
            (dict(prompt=""), "rocm_video_prompt", "提示词"),
            (dict(cfg=2.0, prompt_neg=""), "rocm_video_cfg", "负向提示词"),
            (dict(crf=52), "rocm_video_format", "CRF"),
            (dict(pix_fmt="yuv422p"), "rocm_video_format", "CRF"),
            (dict(shift="bad"), "rocm_video_shift", "偏移"),
            (dict(dit_quant="int8"), "rocm_video_precision", "INT4"),
        ]
        for kwargs, cid, needle in cases:
            p = self.plan(extend_no_audio=True, **kwargs)
            self.assertFalse(p["ok"], kwargs)
            self.assertIn(cid, self._ids(p), (kwargs, self._ids(p)))
            self.assertEqual(p["cmd"], [], kwargs)
            messages = " ".join(c["message"] for c in p["conflicts"])
            self.assertIn(needle, messages, (kwargs, messages))
        # VAE CK fast decode needs the gfx1100 capability; supported builds accept it.
        no_vae_ck = copy.deepcopy(self.doc)
        no_vae_ck["capabilities"].pop("video_vae_attention", None)
        self._assert_rejected(self.plan(no_vae_ck, extend_no_audio=True, rocm_vae_ck=True), "rocm_video_vae_ck")
        ok_ck = self.plan(extend_no_audio=True, rocm_vae_ck=True, attn_quant="ck-int8-tiled")
        self.assertTrue(ok_ck["ok"], ok_ck["conflicts"])
        self.assertEqual(validate_rocm_extend_argv(ok_ck["cmd"])["--quant"], "attn=ck-int8-tiled")
        self.assertTrue(ok_ck["effective"]["rocm_vae_ck"])
        # video_audio missing blocks generate but allows silent modes.
        doc = copy.deepcopy(self.doc)
        doc["capabilities"]["video_audio"] = False
        p = self.plan(doc)
        self._assert_rejected(p, "rocm_video_audio_missing")
        p = self.plan(doc, extend_no_audio=True)
        self._assert_rejected(p, "rocm_video_audio_missing")
        p = self.plan(doc, audio_mode="none")
        self.assertTrue(p["ok"], p["conflicts"])
        # Missing video VAE / models / prompt / checkpoints give readable conflicts.
        for mutate, cid in (
            (lambda s: s.__setitem__("available_dit", []), "rocm_video_dit"),
            (lambda s: s.__setitem__("available_text_encoders", []), "rocm_video_text"),
            (lambda s: s.__setitem__("catalog", []), "rocm_video_vae"),
        ):
            scan = copy.deepcopy(self.scan)
            mutate(scan)
            with patch.object(studio, "scan_models_directory", return_value=scan), \
                 patch.object(studio, "find_tool", side_effect=lambda n: self.ffmpeg if n == "ffmpeg" else self.ffprobe):
                p = studio.compile_video_plan(
                    studio.VideoGenReq(prompt="p", aspect="custom", size="256x256", seconds=1,
                                       video_submode="extend", extend_clip=str(self.audio_clip),
                                       extend_no_audio=True),
                    self.cfg, self.doc, out_path_str="out.mp4", prompt_arg="@p.txt")
            self._assert_rejected(p, cid)
        # No ffprobe -> readable rejection and no command.
        with patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda n: self.ffmpeg if n == "ffmpeg" else None):
            p = studio.compile_video_plan(
                studio.VideoGenReq(prompt="p", aspect="custom", size="256x256", seconds=1,
                                   video_submode="extend", extend_clip=str(self.audio_clip),
                                   extend_no_audio=True),
                self.cfg, self.doc, out_path_str="out.mp4", prompt_arg="@p.txt")
        self._assert_rejected(p, "rocm_video_ffprobe")

    def test_size_grid_and_joint_row_limits(self):
        for size in ("64x64", "96x96", "224x128", "736x1312", "4096x64", "64x4096"):
            p = self.plan(extend_no_audio=True, size=size)
            self.assertTrue(p["ok"], (size, p["conflicts"]))
            self.assertEqual(validate_rocm_extend_argv(p["cmd"])["--size"], size)
        p = self.plan(extend_no_audio=True, aspect="16:9", mp="0.98", size="")
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(validate_rocm_extend_argv(p["cmd"])["--size"], "1312x736")
        for size, msg in (("60x60", "64–4096"), ("96x80", "32 的倍数"), ("4128x64", "64–4096"),
                          ("100x100", "32 的倍数"), ("abc", "自定义尺寸"), ("", None)):
            kw = dict(extend_no_audio=True, size=size)
            if size == "":
                kw.update(aspect="custom")
            p = self.plan(**kw)
            self._assert_rejected(p, "rocm_video_extend_size")
            if msg:
                self.assertIn(msg, p["conflicts"][0]["message"])
        # 2048x2048: target rows fit 65023, but target + context + audio exceed the joint 65535 limit.
        p = self.plan(extend_no_audio=True, size="2048x2048")
        self._assert_rejected(p, "rocm_video_extend_rows")
        self.assertIn("65535", p["conflicts"][0]["message"])
        # 4096x4096 exceeds the target row cap first.
        p = self.plan(extend_no_audio=True, size="4096x4096")
        self._assert_rejected(p, "rocm_video_rows")

    def test_preview_placeholder_and_missing_clip(self):
        for preview in (True, False):
            p = self.plan(extend_clip="", extend_no_audio=True, preview=preview)
            self._assert_rejected(p, "rocm_video_extend_clip")
        p = self.plan(extend_clip="<extend_clip>", extend_no_audio=True, preview=False)
        self._assert_rejected(p, "rocm_video_extend_clip")
        p = self.plan(extend_clip="<extend_clip>", extend_no_audio=True, preview=True)
        self.assertTrue(p["ok"], p["conflicts"])
        flags = validate_rocm_extend_argv(p["cmd"])
        self.assertEqual(flags["--extend"], "<extend_clip>:no-audio")
        self.assertEqual(p["effective"]["extend"]["context_frames"], 39)
        self.assertFalse(p["effective"]["extend"]["known_prefix_source_range"])
        # Real file preview still validates the prefix.
        p = self.plan(preview=True)
        self.assertTrue(p["ok"], p["conflicts"])
        self.assertEqual(p["effective"]["extend"]["prefix_frames"], 48)

    def test_standard_rocm_video_plan_unaffected_by_extend_capability(self):
        base = dict(prompt="一只猫", aspect="custom", size="256x256", seconds=1, seed=12345)
        with patch.object(studio, "scan_models_directory", return_value=self.scan), \
             patch.object(studio, "find_tool", side_effect=lambda n: self.ffmpeg if n == "ffmpeg" else self.ffprobe):
            p_with = studio.compile_video_plan(studio.VideoGenReq(**base), self.cfg, self.doc,
                                               out_path_str="out.mp4", prompt_arg="@prompt.txt")
            without = copy.deepcopy(self.doc)
            del without["capabilities"]["video_extend"]
            p_without = studio.compile_video_plan(studio.VideoGenReq(**base), self.cfg, without,
                                                  out_path_str="out.mp4", prompt_arg="@prompt.txt")
        self.assertTrue(p_with["ok"], p_with["conflicts"])
        self.assertEqual(p_with["cmd"], p_without["cmd"])
        self.assertNotIn("--extend", p_with["cmd"])
        self.assertEqual(p_with["effective"]["rocm_workflow"], "T2V")

    def test_extend_effective_metadata_and_task_title(self):
        p = self.plan(extend_frames=22, extend_at=-3, extend_no_audio=True, extend_clip=str(self.audio_clip))
        self.assertTrue(p["ok"], p["conflicts"])
        ext = p["effective"]["extend"]
        self.assertEqual(ext["path"], str(self.audio_clip))
        self.assertEqual(ext["spec"], f"{self.audio_clip}:22:at=-3:no-audio")
        self.assertEqual(ext["known_prefix_frames"], 48)
        self.assertEqual(ext["known_prefix_source_range"], [0, 48])
        self.assertEqual(ext["context_frames"], 22)
        self.assertEqual(ext["context_source_range"], [26, 48])
        self.assertEqual(ext["context_timeline_range"], [-1, 21])
        self.assertEqual(ext["delivery_frames"], 24)
        self.assertEqual(ext["delivery_source_range"], [48, 72])
        self.assertEqual(ext["sampling_frames"], 39)
        self.assertEqual(ext["target_size"], [256, 256])
        self.assertEqual(p["effective"]["rocm_workflow"], "EXTEND")
        self.assertEqual(p["effective"]["video_submode"], "extend")
        self.assertEqual(p["effective"]["padded_frames"], 39)
        self.assertEqual(p["effective"]["size"], "256x256")
        self.assertEqual(p["effective"]["audio_arg"], "generate")

        req = studio.VideoGenReq(prompt="p", aspect="custom", size="256x256", seconds=1,
                                 video_submode="extend", extend_clip=str(self.audio_clip))
        title = studio._render_task_base_title("video", req, self.doc, step_desc="25步")
        self.assertEqual(title, "视频无缝续写 (ROCm · 24 帧 · 25步)")
        plain = studio.VideoGenReq(prompt="p", aspect="custom", size="256x256", seconds=1)
        self.assertEqual(studio._render_task_base_title("video", plain, self.doc, step_desc="25步"),
                         "生成 1 秒 (22帧 · 25步) 有声视频")
        cuda = dict(self.doc, backend="cuda")
        self.assertEqual(studio._render_task_base_title("video", req, cuda, step_desc=""),
                         "视频无缝续写 (1秒 · 22帧)")

    def test_extend_frame_grid_helpers(self):
        for n, grid in ((2, 5), (5, 5), (6, 22), (22, 22), (24, 39), (39, 39), (40, 56), (124, 124), (125, 141)):
            self.assertEqual(rp._rocm_video_extend_grid_frames(n), grid, n)
        for k, latent in ((5, 2), (17, 2), (18, 7), (22, 7), (34, 7), (35, 12)):
            self.assertEqual(rp._rocm_extend_clip_latent_frames(k), latent, k)
        self.assertEqual(rp._rocm_extend_audio_samples_until(0), 0)
        self.assertEqual(rp._rocm_extend_audio_samples_until(24), 32000)
        self.assertEqual(rp._rocm_extend_audio_samples_until(48), 64000)
        self.assertEqual(rp._rocm_video_extend_frames(1), 24)
        self.assertEqual(rp._rocm_video_extend_frames(5), 120)
        with self.assertRaises(ValueError):
            rp._rocm_video_extend_frames(float("nan"))
        with self.assertRaises(ValueError):
            rp._rocm_video_extend_frames(float("inf"))
        with self.assertRaises(ValueError):
            rp._rocm_video_extend_frames(0)


if __name__ == "__main__":
    unittest.main()
