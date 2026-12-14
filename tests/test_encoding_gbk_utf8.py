# -*- coding: utf-8 -*-
"""Regression tests for Windows Chinese GBK (CP936) <-> UTF-8 interoperability."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_tela
from studio import app as studio_app
from studio import mcp_server


class WindowsGbkUtf8Tests(unittest.TestCase):
    def test_launchers_enforce_utf8_console_and_python_mode(self):
        bat = (ROOT / "启动Tela创作中台.bat").read_text(encoding="utf-8")
        self.assertIn("chcp 65001", bat)
        self.assertIn("PYTHONUTF8=1", bat)
        self.assertIn("PYTHONIOENCODING=utf-8", bat)

        ps1 = (ROOT / "studio" / "bootstrap.ps1").read_text(encoding="utf-8-sig")
        self.assertIn("[Console]::InputEncoding = [System.Text.Encoding]::UTF8", ps1)
        self.assertIn("[Console]::OutputEncoding = [System.Text.Encoding]::UTF8", ps1)
        self.assertIn('$env:PYTHONUTF8 = "1"', ps1)
        self.assertIn('$env:PYTHONIOENCODING = "utf-8"', ps1)

        seen_envs: list[dict[str, str]] = []

        class FakeProc:
            returncode = 0

        def fake_run(cmd, cwd=None, env=None):
            seen_envs.append(dict(env or {}))
            return FakeProc()

        with patch.object(run_tela.subprocess, "run", side_effect=fake_run):
            rc = run_tela._run_supervisor([])
        self.assertEqual(rc, 0)
        self.assertEqual(seen_envs[0].get("PYTHONUTF8"), "1")
        self.assertEqual(seen_envs[0].get("PYTHONIOENCODING"), "utf-8")

    def test_decode_text_bytes_handles_utf8_bom_utf16_and_gbk(self):
        sample = "角色黑蛋取自 RefMod《heidan》，黑母狗——测试"
        self.assertEqual(studio_app._decode_text_bytes(sample.encode("utf-8")), sample)
        self.assertEqual(studio_app._decode_text_bytes(b"\xef\xbb\xbf" + sample.encode("utf-8")), sample)
        self.assertEqual(studio_app._decode_text_bytes(sample.encode("utf-16")), sample)
        self.assertEqual(studio_app._decode_text_bytes(sample.encode("gbk")), sample)

    def test_load_config_reads_gbk_and_utf8_bom_files(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "studio_config.json"
            payload = {"models_dir": r"D:\模型库\MiniMax-H3", "onboarding_done": True}
            cfg_path.write_bytes(json.dumps(payload, ensure_ascii=False).encode("gbk"))
            with patch.object(studio_app, "CONFIG_FILE", cfg_path):
                loaded = studio_app.load_config()
            self.assertEqual(loaded["models_dir"], r"D:\模型库\MiniMax-H3")
            self.assertTrue(loaded["onboarding_done"])

            cfg_path.write_bytes(b"\xef\xbb\xbf" + json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            with patch.object(studio_app, "CONFIG_FILE", cfg_path):
                loaded_bom = studio_app.load_config()
            self.assertEqual(loaded_bom["models_dir"], r"D:\模型库\MiniMax-H3")

    def test_write_utf8_prompt_file_strips_bom_nul_and_normalizes_lf(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "outputs"
            (out_dir / "cache").mkdir(parents=True, exist_ok=True)
            with patch.object(studio_app, "OUTPUT_DIR", out_dir), \
                 patch.object(studio_app.TASKS, "log"):
                pfile = studio_app._write_utf8_prompt_file("test", "\ufeff第一行\r\n第二行\x00测试\r第三行")
            raw = pfile.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertNotIn(b"\r", raw)
            self.assertNotIn(b"\x00", raw)
            self.assertEqual(raw.decode("utf-8"), "第一行\n第二行测试\n第三行")

    def test_prepare_shots_stages_chinese_prompts_to_ascii_at_files(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "outputs"
            (out_dir / "cache").mkdir(parents=True, exist_ok=True)
            cn_img = Path(td) / "中文素材" / "角色_黑蛋.png"
            cn_img.parent.mkdir(parents=True, exist_ok=True)
            cn_img.write_bytes(b"PNGDATA")

            issue27_prompt = (
                "角色黑蛋取自 RefMod《heidan》，黑母狗的具体样貌完全保持一致——"
                "黑色短毛、耳尖微垂；shot：close-up　camera：static｜测试"
            )
            norm_shots = [
                {
                    "prompt": issue27_prompt,
                    "prompt_neg": "模糊、变形——低画质",
                    "seconds": 5.0,
                    "first_frame": str(cn_img),
                    "ref": [f"{cn_img}:0.92mp"],
                },
                {
                    "prompt": "Pure ASCII English prompt",
                    "seconds": 4.0,
                },
            ]
            with patch.object(studio_app, "OUTPUT_DIR", out_dir), \
                 patch.object(studio_app.TASKS, "log"), \
                 patch.object(studio_app, "_win_short_path", side_effect=lambda p: p):
                prepared, staged = studio_app._prepare_shots_for_tela(norm_shots, force_windows_compat=True)

            try:
                # Shot 1 prompt & prompt_neg must become pure-ASCII @file references
                self.assertTrue(prepared[0]["prompt"].startswith("@"))
                self.assertTrue(prepared[0]["prompt"].isascii())
                self.assertTrue(prepared[0]["prompt_neg"].startswith("@"))
                self.assertTrue(prepared[0]["prompt_neg"].isascii())

                p1_path = Path(prepared[0]["prompt"][1:])
                n1_path = Path(prepared[0]["prompt_neg"][1:])
                self.assertEqual(p1_path.read_text(encoding="utf-8"), issue27_prompt)
                self.assertEqual(n1_path.read_text(encoding="utf-8"), "模糊、变形——低画质")

                # Shot 2 pure-ASCII prompt stays inline
                self.assertEqual(prepared[1]["prompt"], "Pure ASCII English prompt")

                # On Windows, non-ASCII first_frame / ref paths are staged to ASCII preserving :0.92mp
                if os.name == "nt":
                    self.assertTrue(prepared[0]["first_frame"].isascii())
                    self.assertTrue(Path(prepared[0]["first_frame"]).is_file())
                    self.assertTrue(prepared[0]["ref"][0].endswith(":0.92mp"))
                    self.assertTrue(prepared[0]["ref"][0].isascii())

                # Serialized JSON is pure ASCII
                dumped = json.dumps({"shots": prepared}, ensure_ascii=True, indent=2)
                self.assertTrue(dumped.isascii())
            finally:
                for sf in staged:
                    sf.unlink(missing_ok=True)

    @unittest.skipUnless(os.name == "nt", "Windows-only CLI staging test")
    def test_stage_tela_cmd_for_windows_preserves_spec_suffixes(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "outputs"
            (out_dir / "cache").mkdir(parents=True, exist_ok=True)
            cn_dir = Path(td) / "中文目录"
            cn_dir.mkdir(parents=True, exist_ok=True)
            ref_img = cn_dir / "人物参考.png"
            mask_img = cn_dir / "遮罩图.png"
            aud_wav = cn_dir / "配音音频.wav"
            ref_img.write_bytes(b"IMG")
            mask_img.write_bytes(b"MSK")
            aud_wav.write_bytes(b"WAV")

            raw_cmd = [
                str(ROOT / "bin" / "tela.exe"),
                "render",
                "--ref", f"{ref_img}:0.92mp:w0-2",
                "--mask", f"{mask_img}:invert:grow=4:feather=8",
                "--audio", f"{aud_wav}:1.5-6.0",
                "--prompt", "中文直传提示词——测试",
                "-o", str(out_dir / "out.mp4"),
            ]
            with patch.object(studio_app, "OUTPUT_DIR", out_dir), \
                 patch.object(studio_app.TASKS, "log"), \
                 patch.object(studio_app, "_win_short_path", side_effect=lambda p: p):
                staged_cmd, staged_files = studio_app._stage_tela_cmd_for_windows(raw_cmd)

            try:
                ref_val = staged_cmd[staged_cmd.index("--ref") + 1]
                mask_val = staged_cmd[staged_cmd.index("--mask") + 1]
                aud_val = staged_cmd[staged_cmd.index("--audio") + 1]
                prompt_val = staged_cmd[staged_cmd.index("--prompt") + 1]

                self.assertTrue(ref_val.isascii())
                self.assertTrue(ref_val.endswith(":0.92mp:w0-2"))
                self.assertTrue(mask_val.isascii())
                self.assertTrue(mask_val.endswith(":invert:grow=4:feather=8"))
                self.assertTrue(aud_val.isascii())
                self.assertTrue(aud_val.endswith(":1.5-6.0"))
                self.assertTrue(prompt_val.startswith("@"))
                self.assertTrue(prompt_val.isascii())
                self.assertEqual(Path(prompt_val[1:]).read_text(encoding="utf-8"), "中文直传提示词——测试")
                self.assertGreaterEqual(len(staged_files), 4)
            finally:
                for sf in staged_files:
                    sf.unlink(missing_ok=True)

    # The CUDA engine's hint nudges to BEST_TELA_VERSION; on a ROCm host the hint drops that.
    @patch.object(studio_app, "_tela_binary_is_rocm", return_value=False)
    def test_last_tela_error_appends_actionable_gbk_utf8_hint(self, _is_rocm):
        tm = studio_app.TaskManager()
        tm.log("tela: No mapping for the Unicode character exists in the target multi-byte code page.")
        err = tm.last_tela_error()
        self.assertIn("No mapping for the Unicode character", err)
        self.assertIn("GBK/UTF-8", err)
        self.assertIn(studio_app.BEST_TELA_VERSION, err)

    def test_mcp_firewall_decodes_gbk_powershell_stderr_without_crashing(self):
        class FakeProc:
            returncode = 1
            stdout = b""
            stderr = "拒绝访问：权限不足".encode("gbk")

        with patch.object(mcp_server, "_is_windows_admin", return_value=True), \
             patch.object(mcp_server.os, "name", "nt"), \
             patch.object(mcp_server.subprocess, "run", return_value=FakeProc()):
            res = mcp_server.configure_lan_firewall_rule(17890, enable=True)
        self.assertFalse(res["ok"])
        self.assertIn("拒绝访问", res["message"])

    @unittest.skipUnless((ROOT / "bin" / "tela.exe").is_file(), "Requires local bin/tela.exe")
    def test_live_tela_dry_run_accepts_staged_chinese_storyboard(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "outputs"
            (out_dir / "cache").mkdir(parents=True, exist_ok=True)
            cn_prompt = "角色黑蛋取自 RefMod《heidan》，黑母狗的具体样貌完全保持一致——黑色短毛｜测试"
            with patch.object(studio_app, "OUTPUT_DIR", out_dir), \
                 patch.object(studio_app.TASKS, "log"):
                prepared, staged = studio_app._prepare_shots_for_tela(
                    [{"frames": 25, "prompt": cn_prompt}],
                    force_windows_compat=True,
                )
            shots_file = Path(td) / "shots.json"
            shots_file.write_text(
                json.dumps({"shots": prepared}, ensure_ascii=True, indent=2),
                encoding="utf-8",
                newline="\n",
            )
            engine = ROOT / "bin" / "tela.exe"
            try:
                version = subprocess.run(
                    [str(engine), "--version"], capture_output=True, timeout=15
                )
                if b"rocm" in (version.stdout + version.stderr).lower():
                    self.skipTest("ROCm engine has no CUDA --dry-run/--shots surface")
                proc = subprocess.run(
                    [
                        str(engine),
                        "render",
                        "--dry-run",
                        "--shots",
                        f"@{shots_file}",
                        "-o",
                        str(Path(td) / "dry.mp4"),
                    ],
                    capture_output=True,
                    timeout=15,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
                data = json.loads(proc.stdout.decode("utf-8"))
                self.assertEqual(data["shots"][0]["prompt"], cn_prompt)
            finally:
                for sf in staged:
                    sf.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
