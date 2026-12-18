"""Tests for classifier_core.py — the StartLux-Decision classifier lifecycle (Task 1).

Covers: default settings, decision-kind detection against the real
decision_config.json schema, model discovery (co-located and sibling -GGUF
layouts), command builders for the llamacpp / prism / prism-wsl backends,
validation, lifecycle helpers (health/status/start/stop/restart/probe) and
OpenChamber endpoint sync. Everything is offline: no network, no WSL, no
real processes — subprocess/urlopen helpers are patched.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import classifier_core as cc
from classifier_core import (
    CLASSIFIER_BACKENDS,
    build_llamacpp_backend_command,
    build_prism_shell_command,
    build_prism_wsl_command,
    build_startlux_decide_command,
    classifier_endpoint_url,
    classifier_health,
    classifier_restart,
    classifier_start,
    classifier_status,
    classifier_stop,
    classifier_test_probe,
    default_classifier_settings,
    default_openchamber_dir,
    detect_llama_env_vk_device,
    discover_classifier_models,
    discover_wsl_classifier_models,
    find_decide_executable,
    read_decision_kind,
    sync_openchamber_classifier,
    validate_classifier_config,
)

IS_WINDOWS = sys.platform == "win32"

EXPECTED_SETTING_KEYS = {
    "backend", "model_root", "selected_model", "gguf_path", "config_dir",
    "mmproj_path", "enable_vision", "host", "port", "backend_port",
    "decide_executable", "ctx_size", "gpu_layers", "flash_attn", "vk_device",
    "device", "think_gate", "think_budget", "extra_args", "wsl_distro",
    "prism_dir", "prism_venv", "prism_model_root", "precision", "max_tokens",
    "prefix_cache", "mem_fraction", "kv_fp8", "stop_main_server_first",
    "stop_on_close",
}


def _write(path: Path, content: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _fake_urlopen_response(payload: bytes):
    resp = mock.MagicMock()
    resp.__enter__.return_value = resp
    resp.read.return_value = payload
    return resp


def _base_cfg(**overrides) -> dict:
    cfg = default_classifier_settings()
    cfg.update({
        "backend": "llamacpp",
        "gguf_path": "/tmp/models/ModelA-GGUF/ModelA-Q4_K_M.gguf",
        "config_dir": "/tmp/models/ModelA",
        "mmproj_path": "/tmp/models/ModelA-GGUF/mmproj-ModelA-F16.gguf",
        "host": "0.0.0.0",
        "port": "8092",
        "backend_port": "8093",
    })
    cfg.update(overrides)
    return cfg


class TestBackends(unittest.TestCase):
    def test_backends_tuple(self):
        self.assertEqual(CLASSIFIER_BACKENDS, ("llamacpp", "prism", "prism-wsl"))


class TestDefaultClassifierSettings(unittest.TestCase):
    def test_all_expected_keys_present(self):
        settings = default_classifier_settings()
        self.assertEqual(set(settings), EXPECTED_SETTING_KEYS)

    def test_backend_default_is_platform_pure(self):
        settings = default_classifier_settings()
        expected = "prism-wsl" if IS_WINDOWS else "llamacpp"
        self.assertEqual(settings["backend"], expected)

    def test_port_defaults(self):
        settings = default_classifier_settings()
        expected_port = "8092" if IS_WINDOWS else "8091"
        self.assertEqual(settings["port"], expected_port)
        self.assertEqual(settings["backend_port"], "8093")

    def test_static_defaults(self):
        settings = default_classifier_settings()
        self.assertEqual(settings["model_root"], "")
        self.assertEqual(settings["selected_model"], "")
        self.assertEqual(settings["gguf_path"], "")
        self.assertEqual(settings["config_dir"], "")
        self.assertEqual(settings["mmproj_path"], "")
        self.assertIs(settings["enable_vision"], False)
        self.assertEqual(settings["host"], "0.0.0.0")
        self.assertEqual(settings["decide_executable"], "")
        self.assertEqual(settings["ctx_size"], "16384")
        self.assertEqual(settings["gpu_layers"], "99")
        self.assertEqual(settings["flash_attn"], "auto")
        self.assertEqual(settings["vk_device"], "")
        self.assertEqual(settings["device"], "")
        self.assertEqual(settings["think_gate"], "0.6")
        self.assertEqual(settings["think_budget"], "4096")
        self.assertEqual(settings["extra_args"], "")
        self.assertEqual(settings["wsl_distro"], "Ubuntu")
        self.assertEqual(settings["prism_dir"], "~/src/StartLux-Prism")
        self.assertEqual(settings["prism_venv"], "~/src/StartLux-Prism/.venv")
        self.assertEqual(settings["prism_model_root"], "~/models")
        self.assertEqual(settings["precision"], "w4a8")
        self.assertEqual(settings["max_tokens"], "2048")
        self.assertEqual(settings["prefix_cache"], "0")
        self.assertEqual(settings["mem_fraction"], "0.95")
        self.assertIs(settings["kv_fp8"], False)
        self.assertIs(settings["stop_main_server_first"], False)
        self.assertIs(settings["stop_on_close"], True)

    def test_values_are_json_types(self):
        for key, value in default_classifier_settings().items():
            self.assertIsInstance(value, (str, bool), f"{key} has non-JSON type")

    def test_deterministic(self):
        self.assertEqual(default_classifier_settings(), default_classifier_settings())


class TestReadDecisionKind(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _cfg_dir(self, decision: dict, config: dict | None = None) -> Path:
        cfg_dir = self.dir / "ModelX"
        _write(cfg_dir / "decision_config.json", json.dumps(decision))
        if config is not None:
            _write(cfg_dir / "config.json", json.dumps(config))
        return cfg_dir

    def test_instant_via_bidirectional_prompt_attention(self):
        # Real StartLux-Decision-v1.1-4B-Instant schema.
        cfg_dir = self._cfg_dir({
            "format": "lodestar-letter-readout-v1",
            "letter_token_ids": [1, 2, 3],
            "temperature_by_type": {"choice": 0.0},
            "max_options_per_pass": 26,
            "wide_choice": {"enabled": False},
            "prompt_attention": "bidirectional",
        })
        self.assertEqual(read_decision_kind(cfg_dir), "instant")

    def test_auto_think_causal_v1_1_folder(self):
        # Real AutoThink folders are causal with the lodestar format.
        cfg_dir = self._cfg_dir({"format": "lodestar-letter-readout-v1"})
        self.assertEqual(read_decision_kind(cfg_dir), "auto_think")

    def test_v1_format_without_auto_think(self):
        cfg_dir = self._cfg_dir({"format": "StartLux-Decision-v1"})
        self.assertEqual(read_decision_kind(cfg_dir), "v1")

    def test_auto_think_block_beats_v1_format(self):
        cfg_dir = self._cfg_dir({
            "format": "StartLux-Decision-v1",
            "auto_think": {"enabled": True},
        })
        self.assertEqual(read_decision_kind(cfg_dir), "auto_think")

    def test_explicit_kind_key(self):
        self.assertEqual(read_decision_kind(self._cfg_dir({"kind": "instant"})), "instant")
        self.assertEqual(read_decision_kind(self._cfg_dir({"kind": "v1"})), "v1")

    def test_explicit_mode_key(self):
        self.assertEqual(read_decision_kind(self._cfg_dir({"mode": "auto"})), "auto_think")
        self.assertEqual(read_decision_kind(self._cfg_dir({"mode": "auto_think"})), "auto_think")

    def test_thinking_true_is_auto_think(self):
        self.assertEqual(read_decision_kind(self._cfg_dir({"thinking": True})), "auto_think")

    def test_config_json_jev_prompt_attention_fallback(self):
        cfg_dir = self._cfg_dir(
            {"format": "lodestar-letter-readout-v1"},
            config={"jev_prompt_attention": "bidirectional"},
        )
        self.assertEqual(read_decision_kind(cfg_dir), "instant")

    def test_missing_file_is_unknown(self):
        self.assertEqual(read_decision_kind(self.dir / "nope"), "unknown")

    def test_invalid_json_is_unknown(self):
        cfg_dir = self.dir / "bad"
        _write(cfg_dir / "decision_config.json", "{not json")
        self.assertEqual(read_decision_kind(cfg_dir), "unknown")

    def test_accepts_string_path(self):
        cfg_dir = self._cfg_dir({"prompt_attention": "bidirectional"})
        self.assertEqual(read_decision_kind(str(cfg_dir)), "instant")


class TestDiscoverClassifierModels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "models"
        self.root.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sibling_layout_with_mmproj(self):
        # StartLux-Decision-v1.1-4B-Instant-GGUF/ + sibling StartLux-Decision-v1.1-4B-Instant/
        gguf_dir = self.root / "ModelA-GGUF"
        _write(gguf_dir / "ModelA-Q4_K_M.gguf", "gguf-bytes")
        _write(gguf_dir / "mmproj-ModelA-F16.gguf", "mmproj-bytes")
        _write(self.root / "ModelA" / "decision_config.json",
               json.dumps({"format": "lodestar-letter-readout-v1",
                           "prompt_attention": "bidirectional"}))

        models = discover_classifier_models([str(self.root)])
        self.assertEqual(len(models), 1)
        entry = models[0]
        self.assertEqual(entry["label"], "ModelA")
        self.assertEqual(entry["name"], "ModelA-Q4_K_M")
        self.assertEqual(entry["kind"], "instant")
        self.assertEqual(entry["gguf_path"], str(gguf_dir / "ModelA-Q4_K_M.gguf"))
        self.assertEqual(entry["config_dir"], str(self.root / "ModelA"))
        self.assertEqual(entry["mmproj_path"], str(gguf_dir / "mmproj-ModelA-F16.gguf"))
        self.assertEqual(entry["size_gib"], round(10 / (1024 ** 3), 2))  # "gguf-bytes" = 10 bytes

    def test_colocated_layout(self):
        # AutoThink style: config.json + decision_config.json beside the GGUF.
        gguf_dir = self.root / "ModelB-GGUF"
        _write(gguf_dir / "ModelB-Q4_K_M.gguf", "gguf")
        _write(gguf_dir / "mmproj-ModelB-F16.gguf", "mmproj")
        _write(gguf_dir / "decision_config.json",
               json.dumps({"format": "lodestar-letter-readout-v1"}))

        models = discover_classifier_models([self.root])
        self.assertEqual(len(models), 1)
        entry = models[0]
        self.assertEqual(entry["label"], "ModelB")  # -GGUF suffix stripped for display
        self.assertEqual(entry["kind"], "auto_think")
        self.assertEqual(entry["config_dir"], str(gguf_dir))
        self.assertEqual(entry["mmproj_path"], str(gguf_dir / "mmproj-ModelB-F16.gguf"))

    def test_mmproj_files_are_not_primary_models(self):
        gguf_dir = self.root / "ModelC-GGUF"
        _write(gguf_dir / "ModelC-Q4_K_M.gguf", "gguf")
        _write(gguf_dir / "mmproj-ModelC-F16.gguf", "mmproj")
        _write(gguf_dir / "decision_config.json", json.dumps({"format": "v"}))
        models = discover_classifier_models([self.root])
        self.assertEqual(len(models), 1)
        self.assertEqual(Path(models[0]["gguf_path"]).name, "ModelC-Q4_K_M.gguf")

    def test_gguf_without_config_is_skipped(self):
        _write(self.root / "Random-GGUF" / "random.gguf", "gguf")
        self.assertEqual(discover_classifier_models([self.root]), [])

    def test_dedup_overlapping_roots_and_sorted(self):
        gguf_dir = self.root / "ModelD-GGUF"
        _write(gguf_dir / "ModelD-Q4_K_M.gguf", "a" * 2048)
        _write(gguf_dir / "decision_config.json", json.dumps({"format": "v"}))
        models = discover_classifier_models([self.root, str(gguf_dir)])
        self.assertEqual(len(models), 1)

    def test_missing_root_is_ignored(self):
        self.assertEqual(discover_classifier_models([str(self.root / "nope")]), [])
        self.assertEqual(discover_classifier_models([]), [])


class TestBuildLlamacppBackendCommand(unittest.TestCase):
    def test_base_command(self):
        with mock.patch.object(cc, "detect_llama_env_vk_device", return_value=""):
            cmd, env = build_llamacpp_backend_command(
                "/opt/llama-server", _base_cfg(), "auto_think")
        self.assertEqual(cmd[:2], ["/opt/llama-server", "-m"])
        self.assertIn("/tmp/models/ModelA-GGUF/ModelA-Q4_K_M.gguf", cmd)
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
        self.assertEqual(cmd[cmd.index("--port") + 1], "8093")
        self.assertEqual(cmd[cmd.index("-ngl") + 1], "99")
        self.assertEqual(cmd[cmd.index("-c") + 1], "16384")
        self.assertEqual(env, {})

    def test_instant_adds_bidirectional_flags(self):
        cmd, _ = build_llamacpp_backend_command("/opt/llama-server", _base_cfg(), "instant")
        self.assertEqual(cmd[cmd.index("--parallel") + 1], "1")
        self.assertEqual(cmd[cmd.index("--ctx-checkpoints") + 1], "0")
        self.assertEqual(cmd[cmd.index("--batch-size") + 1], "16384")
        self.assertEqual(cmd[cmd.index("--ubatch-size") + 1], "16384")

    def test_vision_adds_mmproj_flags(self):
        cmd, _ = build_llamacpp_backend_command(
            "/opt/llama-server", _base_cfg(enable_vision=True), "auto_think")
        self.assertEqual(cmd[cmd.index("--mmproj") + 1],
                         "/tmp/models/ModelA-GGUF/mmproj-ModelA-F16.gguf")
        self.assertEqual(cmd[cmd.index("--image-min-tokens") + 1], "64")
        self.assertEqual(cmd[cmd.index("--image-max-tokens") + 1], "1024")

    def test_vision_without_mmproj_is_skipped(self):
        cfg = _base_cfg(enable_vision=True, mmproj_path="")
        cmd, _ = build_llamacpp_backend_command("/opt/llama-server", cfg, "auto_think")
        self.assertNotIn("--mmproj", cmd)

    def test_vision_disabled_is_skipped(self):
        cfg = _base_cfg(enable_vision=False)
        cmd, _ = build_llamacpp_backend_command("/opt/llama-server", cfg, "auto_think")
        self.assertNotIn("--mmproj", cmd)

    def test_flash_attn_and_device(self):
        cfg = _base_cfg(flash_attn="on", device="CUDA0")
        cmd, _ = build_llamacpp_backend_command("/opt/llama-server", cfg, "auto_think")
        self.assertEqual(cmd[cmd.index("--flash-attn") + 1], "on")
        self.assertEqual(cmd[cmd.index("-dev") + 1], "CUDA0")

    def test_blank_flash_attn_is_skipped(self):
        cfg = _base_cfg(flash_attn="")
        cmd, _ = build_llamacpp_backend_command("/opt/llama-server", cfg, "auto_think")
        self.assertNotIn("--flash-attn", cmd)

    def test_extra_args_split_with_shlex(self):
        cfg = _base_cfg(extra_args="--no-mmap --mlock")
        cmd, _ = build_llamacpp_backend_command("/opt/llama-server", cfg, "auto_think")
        self.assertIn("--no-mmap", cmd)
        self.assertIn("--mlock", cmd)

    def test_vk_device_env(self):
        cfg = _base_cfg(vk_device="1")
        _, env = build_llamacpp_backend_command("/opt/llama-server", cfg, "auto_think")
        self.assertEqual(env["GGML_VK_VISIBLE_DEVICES"], "1")

    def test_vk_device_falls_back_to_llama_env(self):
        cfg = _base_cfg(vk_device="")
        with mock.patch.object(cc, "detect_llama_env_vk_device", return_value="0"):
            _, env = build_llamacpp_backend_command("/opt/llama-server", cfg, "auto_think")
        self.assertEqual(env["GGML_VK_VISIBLE_DEVICES"], "0")

    def test_no_vk_env_when_unset(self):
        cfg = _base_cfg(vk_device="")
        with mock.patch.object(cc, "detect_llama_env_vk_device", return_value=""):
            _, env = build_llamacpp_backend_command("/opt/llama-server", cfg, "auto_think")
        self.assertNotIn("GGML_VK_VISIBLE_DEVICES", env)


class TestBuildStartluxDecideCommand(unittest.TestCase):
    def test_base_argv(self):
        cmd, env = build_startlux_decide_command(
            "startlux-decide", _base_cfg(selected_model="ModelA"), "auto_think")
        self.assertEqual(cmd[0], "startlux-decide")
        self.assertEqual(cmd[1], "serve")
        self.assertEqual(cmd[cmd.index("--model") + 1], "/tmp/models/ModelA")
        self.assertEqual(cmd[cmd.index("--backend") + 1], "llamacpp")
        self.assertEqual(cmd[cmd.index("--llamacpp-url") + 1], "http://127.0.0.1:8093")
        self.assertEqual(cmd[cmd.index("--host") + 1], "0.0.0.0")
        self.assertEqual(cmd[cmd.index("--port") + 1], "8092")
        self.assertEqual(cmd[cmd.index("--name") + 1], "ModelA")
        self.assertEqual(env, {})

    def test_model_name_falls_back_to_config_dir(self):
        cmd, _ = build_startlux_decide_command("startlux-decide", _base_cfg(), "auto_think")
        self.assertEqual(cmd[cmd.index("--name") + 1], "ModelA")

    def test_no_images_when_vision_disabled(self):
        cfg = _base_cfg(enable_vision=False)
        cmd, _ = build_startlux_decide_command("startlux-decide", cfg, "auto_think")
        self.assertIn("--no-images", cmd)

    def test_no_images_when_no_mmproj(self):
        cfg = _base_cfg(enable_vision=True, mmproj_path="")
        cmd, _ = build_startlux_decide_command("startlux-decide", cfg, "auto_think")
        self.assertIn("--no-images", cmd)

    def test_no_images_absent_with_vision(self):
        cfg = _base_cfg(enable_vision=True)
        cmd, _ = build_startlux_decide_command("startlux-decide", cfg, "auto_think")
        self.assertNotIn("--no-images", cmd)

    def test_bidir_env_for_instant(self):
        _, env = build_startlux_decide_command("startlux-decide", _base_cfg(), "instant")
        self.assertEqual(env["STARTLUX_LLAMACPP_BIDIR"], "server")

    def test_no_bidir_env_for_other_kinds(self):
        _, env = build_startlux_decide_command("startlux-decide", _base_cfg(), "auto_think")
        self.assertNotIn("STARTLUX_LLAMACPP_BIDIR", env)

    def test_gate_and_budget_passed_when_set(self):
        cmd, _ = build_startlux_decide_command("startlux-decide", _base_cfg(), "auto_think")
        self.assertEqual(cmd[cmd.index("--gate") + 1], "0.6")
        self.assertEqual(cmd[cmd.index("--think-budget") + 1], "4096")

    def test_gate_and_budget_skipped_when_blank(self):
        cfg = _base_cfg(think_gate="", think_budget="")
        cmd, _ = build_startlux_decide_command("startlux-decide", cfg, "auto_think")
        self.assertNotIn("--gate", cmd)
        self.assertNotIn("--think-budget", cmd)


class TestPrismCommands(unittest.TestCase):
    def test_shell_command_invokes_server_module(self):
        cmd = build_prism_shell_command(_base_cfg())
        self.assertIn("-m startlux_prism.server", cmd)
        self.assertIn("--gguf", cmd)
        self.assertIn("--model-dir", cmd)
        self.assertIn("--precision w4a8", cmd)
        self.assertIn("--mmproj none", cmd)  # vision disabled by default
        self.assertIn("--host 0.0.0.0", cmd)
        self.assertIn("--port 8092", cmd)
        self.assertIn("--mem-fraction 0.95", cmd)
        self.assertIn("--prefix-cache 0", cmd)
        self.assertIn("--max-tokens 2048", cmd)
        self.assertNotIn("--kv-fp8", cmd)

    def test_shell_command_uses_venv_python(self):
        cmd = build_prism_shell_command(_base_cfg())
        self.assertIn("~/src/StartLux-Prism/.venv/bin/python", cmd)

    def test_kv_fp8_flag(self):
        cmd = build_prism_shell_command(_base_cfg(kv_fp8=True))
        self.assertIn("--kv-fp8", cmd)

    def test_mmproj_path_when_vision_enabled(self):
        cfg = _base_cfg(enable_vision=True,
                        mmproj_path="/root/models/ModelA-GGUF/mmproj-ModelA-F16.gguf")
        cmd = build_prism_shell_command(cfg)
        self.assertIn("--mmproj /root/models/ModelA-GGUF/mmproj-ModelA-F16.gguf", cmd)
        self.assertNotIn("--mmproj none", cmd)

    def test_paths_with_spaces_are_quoted(self):
        cfg = _base_cfg(gguf_path="/root/my models/a.gguf")
        cmd = build_prism_shell_command(cfg)
        self.assertIn("'/root/my models/a.gguf'", cmd)

    def test_wsl_command_wrapper(self):
        cfg = _base_cfg(wsl_distro="Ubuntu")
        command = build_prism_wsl_command(cfg)
        self.assertEqual(command[:6], ["wsl", "-d", "Ubuntu", "--", "bash", "-lc"])
        self.assertEqual(command[6], build_prism_shell_command(cfg))


class TestFindDecideExecutable(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_configured_path_wins(self):
        exe = _write(Path(self.tmp.name) / "bin" / "startlux-decide", "#!/bin/sh\n")
        self.assertEqual(find_decide_executable(str(exe)), str(exe))

    def test_which_fallback(self):
        with mock.patch.object(cc.shutil, "which", return_value="/usr/bin/startlux-decide"):
            self.assertEqual(find_decide_executable(""), "/usr/bin/startlux-decide")

    def test_venv_bin_candidate(self):
        home = Path(self.tmp.name)
        exe = _write(home / ".venvs" / "startlux-decide" / "bin" / "startlux-decide", "#!/bin/sh\n")
        with mock.patch.object(cc.shutil, "which", return_value=None), \
                mock.patch.object(Path, "home", return_value=home):
            self.assertEqual(find_decide_executable(""), str(exe))

    def test_venv_scripts_candidate_windows(self):
        home = Path(self.tmp.name)
        exe = _write(home / ".venvs" / "startlux-decide" / "Scripts" / "startlux-decide.exe", "x")
        with mock.patch.object(cc.shutil, "which", return_value=None), \
                mock.patch.object(Path, "home", return_value=home):
            self.assertEqual(find_decide_executable(""), str(exe))

    def test_nothing_found(self):
        empty_home = Path(self.tmp.name) / "empty"
        with mock.patch.object(cc.shutil, "which", return_value=None), \
                mock.patch.object(Path, "home", return_value=empty_home):
            self.assertEqual(find_decide_executable(""), "")


class TestDetectLlamaEnvVkDevice(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_env_file(self):
        _write(self.home / ".config" / "llama" / "env",
               "GGML_VK_VISIBLE_DEVICES=1\nOTHER=2\n")
        with mock.patch.object(Path, "home", return_value=self.home):
            self.assertEqual(detect_llama_env_vk_device(), "1")

    def test_strips_quotes(self):
        _write(self.home / ".config" / "llama" / "env", 'GGML_VK_VISIBLE_DEVICES="0,1"\n')
        with mock.patch.object(Path, "home", return_value=self.home):
            self.assertEqual(detect_llama_env_vk_device(), "0,1")

    def test_missing_file(self):
        with mock.patch.object(Path, "home", return_value=self.home):
            self.assertEqual(detect_llama_env_vk_device(), "")

    def test_key_absent(self):
        _write(self.home / ".config" / "llama" / "env", "SOMETHING=else\n")
        with mock.patch.object(Path, "home", return_value=self.home):
            self.assertEqual(detect_llama_env_vk_device(), "")


class TestValidateClassifierConfig(unittest.TestCase):
    def test_valid_llamacpp(self):
        self.assertEqual(validate_classifier_config(_base_cfg(), "/opt/llama-server"), [])

    def test_valid_prism(self):
        cfg = _base_cfg(backend="prism-wsl")
        self.assertEqual(validate_classifier_config(cfg), [])

    def test_unknown_backend(self):
        errors = validate_classifier_config(_base_cfg(backend="vllm"), "/opt/llama-server")
        self.assertTrue(any("backend" in e.lower() for e in errors))

    def test_bad_port(self):
        errors = validate_classifier_config(_base_cfg(port="0"), "/opt/llama-server")
        self.assertTrue(errors)
        errors = validate_classifier_config(_base_cfg(port="70000"), "/opt/llama-server")
        self.assertTrue(errors)

    def test_port_conflict_for_llamacpp(self):
        errors = validate_classifier_config(_base_cfg(port="8093"), "/opt/llama-server")
        self.assertTrue(any("backend" in e.lower() or "port" in e.lower() for e in errors))

    def test_missing_llama_server_for_llamacpp(self):
        errors = validate_classifier_config(_base_cfg(), "")
        self.assertTrue(any("llama-server" in e.lower() for e in errors))

    def test_missing_gguf_for_prism(self):
        errors = validate_classifier_config(_base_cfg(backend="prism", gguf_path=""))
        self.assertTrue(any("gguf" in e.lower() for e in errors))

    def test_bad_mem_fraction(self):
        for bad in ("0", "1.5", "abc"):
            errors = validate_classifier_config(_base_cfg(mem_fraction=bad), "/opt/llama-server")
            self.assertTrue(errors, f"mem_fraction={bad!r} should fail")

    def test_bad_ctx_size(self):
        errors = validate_classifier_config(_base_cfg(ctx_size="0"), "/opt/llama-server")
        self.assertTrue(errors)
        errors = validate_classifier_config(_base_cfg(ctx_size="abc"), "/opt/llama-server")
        self.assertTrue(errors)

    def test_negative_prefix_cache(self):
        errors = validate_classifier_config(_base_cfg(prefix_cache="-1"), "/opt/llama-server")
        self.assertTrue(errors)

    def test_bad_flash_attn(self):
        errors = validate_classifier_config(_base_cfg(flash_attn="maybe"), "/opt/llama-server")
        self.assertTrue(errors)

    def test_bad_precision(self):
        errors = validate_classifier_config(_base_cfg(backend="prism", precision="fp16"))
        self.assertTrue(errors)

    def test_wsl_paths_are_not_checked_locally(self):
        # prism-wsl gguf paths live inside WSL; a missing local file must not fail.
        cfg = _base_cfg(backend="prism-wsl", gguf_path="/root/models/x.gguf")
        self.assertEqual(validate_classifier_config(cfg), [])


class TestClassifierEndpointUrl(unittest.TestCase):
    def test_wildcard_normalized(self):
        url = classifier_endpoint_url(_base_cfg(host="0.0.0.0", port="8092"))
        self.assertEqual(url, "http://127.0.0.1:8092/v1/systemone")

    def test_blank_host_normalized(self):
        url = classifier_endpoint_url(_base_cfg(host=""))
        self.assertTrue(url.startswith("http://127.0.0.1:"))

    def test_explicit_host_kept(self):
        url = classifier_endpoint_url(_base_cfg(host="localhost", port="9000"))
        self.assertEqual(url, "http://localhost:9000/v1/systemone")


class TestClassifierHealth(unittest.TestCase):
    def test_health_ok(self):
        payload = json.dumps({"status": "ok", "model": "ModelA", "kind": "instant",
                              "images": True}).encode()
        with mock.patch("urllib.request.urlopen", return_value=_fake_urlopen_response(payload)):
            health = classifier_health(_base_cfg())
        self.assertEqual(health["model"], "ModelA")
        self.assertEqual(health["kind"], "instant")
        self.assertIs(health["images"], True)

    def test_models_fallback_when_health_lacks_model(self):
        health_payload = json.dumps({"status": "ok"}).encode()
        models_payload = json.dumps({"models": [{"name": "ModelB"}]}).encode()
        with mock.patch("urllib.request.urlopen",
                        side_effect=[_fake_urlopen_response(health_payload),
                                     _fake_urlopen_response(models_payload)]):
            health = classifier_health(_base_cfg())
        self.assertEqual(health["model"], "ModelB")

    def test_connection_error_is_graceful(self):
        with mock.patch("urllib.request.urlopen",
                        side_effect=urllib.error.URLError("refused")):
            self.assertEqual(classifier_health(_base_cfg()), {})

    def test_bad_json_is_graceful(self):
        with mock.patch("urllib.request.urlopen",
                        return_value=_fake_urlopen_response(b"not json")):
            self.assertEqual(classifier_health(_base_cfg()), {})


class TestClassifierStatus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self._home_patch = mock.patch.object(Path, "home", return_value=self.home)
        self._home_patch.start()

    def tearDown(self):
        self._home_patch.stop()
        self.tmp.cleanup()

    def test_stopped(self):
        with mock.patch.object(cc, "_port_is_listening", return_value=False), \
                mock.patch.object(cc, "classifier_health", return_value={}):
            status = classifier_status(_base_cfg())
        self.assertEqual(status["state"], "stopped")
        self.assertFalse(status["listening"])
        self.assertEqual(status["endpoint"], "http://127.0.0.1:8092/v1/systemone")
        self.assertEqual(status["backend"], "llamacpp")
        self.assertFalse(status["managed"])
        self.assertEqual(status["model"], "")
        self.assertEqual(status["kind"], "")
        self.assertIsNone(status["images"])

    def test_running_managed(self):
        state_path = self.home / ".config" / "llama-server-launcher" / "classifier-pids.json"
        _write(state_path, json.dumps({"backend": "llamacpp", "port": 8092,
                                       "decide_pid": 4242, "llama_server_pid": 4243}))
        health = {"model": "ModelA", "kind": "instant", "images": False}
        with mock.patch.object(cc, "_port_is_listening", return_value=True), \
                mock.patch.object(cc, "classifier_health", return_value=health), \
                mock.patch.object(cc, "_pid_alive", return_value=True):
            status = classifier_status(_base_cfg())
        self.assertEqual(status["state"], "running")
        self.assertTrue(status["listening"])
        self.assertTrue(status["managed"])
        self.assertEqual(status["model"], "ModelA")
        self.assertEqual(status["kind"], "instant")

    def test_running_unmanaged(self):
        with mock.patch.object(cc, "_port_is_listening", return_value=True), \
                mock.patch.object(cc, "classifier_health",
                                  return_value={"model": "ext", "kind": "v1"}), \
                mock.patch.object(cc, "_pid_alive", return_value=False):
            status = classifier_status(_base_cfg())
        self.assertEqual(status["state"], "running")
        self.assertFalse(status["managed"])
        self.assertEqual(status["model"], "ext")


class TestClassifierStart(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self._home_patch = mock.patch.object(Path, "home", return_value=self.home)
        self._home_patch.start()

    def tearDown(self):
        self._home_patch.stop()
        self.tmp.cleanup()

    def test_refuses_when_port_in_use(self):
        with mock.patch.object(cc, "_port_is_listening", return_value=True):
            with self.assertRaises(RuntimeError) as ctx:
                classifier_start(_base_cfg(), "/opt/llama-server")
        self.assertIn("8092", str(ctx.exception))

    def test_refuses_when_backend_port_in_use(self):
        calls = {"n": 0}

        def fake_listening(port, host="127.0.0.1"):
            calls["n"] += 1
            return calls["n"] == 2  # main port free, backend port busy

        with mock.patch.object(cc, "_port_is_listening", side_effect=fake_listening), \
                mock.patch.object(cc, "find_decide_executable", return_value="/usr/bin/startlux-decide"):
            with self.assertRaises(RuntimeError) as ctx:
                classifier_start(_base_cfg(), "/opt/llama-server")
        self.assertIn("8093", str(ctx.exception))

    def test_llamacpp_start_flow(self):
        calls = {"n": 0}

        def fake_listening(port, host="127.0.0.1"):
            calls["n"] += 1
            return calls["n"] > 2  # pre-checks free, waits succeed

        backend_proc = SimpleNamespace(pid=111, poll=mock.Mock(return_value=None))
        decide_proc = SimpleNamespace(pid=222, poll=mock.Mock(return_value=None))
        with mock.patch.object(cc, "_port_is_listening", side_effect=fake_listening), \
                mock.patch.object(cc, "_spawn_detached",
                                  side_effect=[backend_proc, decide_proc]) as spawn, \
                mock.patch.object(cc, "find_decide_executable", return_value="/usr/bin/startlux-decide"), \
                mock.patch("time.sleep"):
            message = classifier_start(_base_cfg(), "/opt/llama-server")

        self.assertIn("http://127.0.0.1:8092/v1/systemone", message)
        self.assertEqual(spawn.call_count, 2)
        backend_cmd = spawn.call_args_list[0].args[0]
        decide_cmd = spawn.call_args_list[1].args[0]
        self.assertEqual(backend_cmd[0], "/opt/llama-server")
        self.assertEqual(decide_cmd[0], "/usr/bin/startlux-decide")
        self.assertEqual(decide_cmd[1], "serve")
        state_path = self.home / ".config" / "llama-server-launcher" / "classifier-pids.json"
        self.assertTrue(state_path.is_file())
        state = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(state["decide_pid"], 222)
        self.assertEqual(state["llama_server_pid"], 111)

    def test_backend_exit_fails_fast(self):
        # All ports free; the spawned backend exits immediately -> fail fast with log tail.
        backend_proc = SimpleNamespace(pid=111, poll=mock.Mock(return_value=1), returncode=1)
        dead_log = self.home / ".cache" / "llama-server-launcher" / "classifier-llamacpp.log"
        _write(dead_log, "boom: bad gguf\n")
        with mock.patch.object(cc, "_port_is_listening", return_value=False), \
                mock.patch.object(cc, "_spawn_detached", return_value=backend_proc), \
                mock.patch.object(cc, "find_decide_executable", return_value="/usr/bin/startlux-decide"), \
                mock.patch.object(cc, "_pid_alive", return_value=False), \
                mock.patch.object(cc, "_terminate_pid"), \
                mock.patch("time.sleep"):
            with self.assertRaises(RuntimeError) as ctx:
                classifier_start(_base_cfg(), "/opt/llama-server")
        self.assertIn("exited", str(ctx.exception).lower())

    def test_missing_decide_executable_refuses_before_spawn(self):
        with mock.patch.object(cc, "_port_is_listening", return_value=False), \
                mock.patch.object(cc, "find_decide_executable", return_value=""), \
                mock.patch.object(cc, "_spawn_detached") as spawn:
            with self.assertRaises(RuntimeError):
                classifier_start(_base_cfg(), "/opt/llama-server")
        spawn.assert_not_called()

    def test_prism_wsl_start_flow(self):
        calls = {"n": 0}

        def fake_listening(port, host="127.0.0.1"):
            calls["n"] += 1
            return calls["n"] > 1  # pre-check free, wait succeeds

        with mock.patch.object(cc, "_port_is_listening", side_effect=fake_listening), \
                mock.patch.object(cc, "_wsl_bash", return_value=SimpleNamespace(returncode=0, stdout=b"", stderr=b"")) as wsl, \
                mock.patch.object(cc, "_wsl_read_pidfile", return_value=4242), \
                mock.patch.object(cc, "_pid_alive", return_value=True), \
                mock.patch("time.sleep"):
            message = classifier_start(_base_cfg(backend="prism-wsl"))

        self.assertIn("http://127.0.0.1:8092/v1/systemone", message)
        launch_script = wsl.call_args.args[1]
        self.assertIn("startlux_prism.server", launch_script)
        self.assertIn("nohup", launch_script)
        self.assertIn("prism-classifier.pid", launch_script)

    def test_prism_immediate_exit_fails(self):
        with mock.patch.object(cc, "_port_is_listening", return_value=False), \
                mock.patch.object(cc, "_wsl_bash",
                                  side_effect=[SimpleNamespace(returncode=0, stdout=b"", stderr=b""),
                                               SimpleNamespace(returncode=0, stdout=b"crash log\n", stderr=b"")]), \
                mock.patch.object(cc, "_wsl_read_pidfile", return_value=4242), \
                mock.patch.object(cc, "_pid_alive", return_value=False), \
                mock.patch("time.sleep"):
            with self.assertRaises(RuntimeError):
                classifier_start(_base_cfg(backend="prism-wsl"))


class TestClassifierStop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self._home_patch = mock.patch.object(Path, "home", return_value=self.home)
        self._home_patch.start()

    def tearDown(self):
        self._home_patch.stop()
        self.tmp.cleanup()

    def _write_state(self, **extra):
        state = {"backend": "llamacpp", "port": 8092, "backend_port": 8093,
                 "decide_pid": 222, "llama_server_pid": 111,
                 "gguf": "/tmp/models/ModelA-GGUF/ModelA-Q4_K_M.gguf",
                 "model": "ModelA"}
        state.update(extra)
        path = self.home / ".config" / "llama-server-launcher" / "classifier-pids.json"
        _write(path, json.dumps(state))
        return path

    def test_llamacpp_stops_decide_then_server(self):
        state_path = self._write_state()
        order = []

        def fake_terminate(pid):
            order.append(pid)

        cmdlines = {222: "/usr/bin/python /x/startlux-decide serve --model /tmp/models/ModelA",
                    111: "/opt/llama-server -m /tmp/models/ModelA-GGUF/ModelA-Q4_K_M.gguf"}
        with mock.patch.object(cc, "_pid_alive", return_value=True), \
                mock.patch.object(cc, "_process_cmdline",
                                  side_effect=lambda pid, distro="": cmdlines.get(pid, "")), \
                mock.patch.object(cc, "_terminate_pid", side_effect=fake_terminate):
            message = classifier_stop(_base_cfg())

        self.assertEqual(order, [222, 111])  # decide first, then the backend
        self.assertFalse(state_path.exists())
        self.assertIn("stopped", message.lower())

    def test_never_kills_unrelated_process(self):
        self._write_state()
        with mock.patch.object(cc, "_pid_alive", return_value=True), \
                mock.patch.object(cc, "_process_cmdline", return_value="notepad.exe"), \
                mock.patch.object(cc, "_terminate_pid") as terminate:
            message = classifier_stop(_base_cfg())
        terminate.assert_not_called()
        self.assertIn("skipped", message.lower())

    def test_nothing_to_stop(self):
        message = classifier_stop(_base_cfg())
        self.assertTrue(message)

    def test_stale_pidfile_is_cleaned(self):
        pidfile = self.home / ".cache" / "llama-server-launcher" / "prism-classifier.pid"
        _write(pidfile, "4242\n")
        with mock.patch.object(cc, "_pid_alive", return_value=False):
            message = classifier_stop(_base_cfg(backend="prism"))
        self.assertFalse(pidfile.exists())
        self.assertTrue(message)

    def test_prism_wsl_stop_uses_wsl(self):
        with mock.patch.object(cc, "_wsl_read_pidfile", return_value=4242), \
                mock.patch.object(cc, "_process_cmdline",
                                  return_value="/root/src/StartLux-Prism/.venv/bin/python -m startlux_prism.server"), \
                mock.patch.object(cc, "_wsl_bash",
                                  side_effect=lambda *a, **k: SimpleNamespace(returncode=0, stdout=b"", stderr=b"")) as wsl, \
                mock.patch.object(cc, "_pid_alive", return_value=True), \
                mock.patch("time.sleep"):
            message = classifier_stop(_base_cfg(backend="prism-wsl"))
        scripts = [c.args[1] for c in wsl.call_args_list]
        self.assertTrue(any("kill" in s for s in scripts))
        self.assertTrue(any("rm -f" in s for s in scripts))
        self.assertTrue(message)


class TestClassifierRestart(unittest.TestCase):
    def test_stop_then_start(self):
        with mock.patch.object(cc, "classifier_stop", return_value="stopped") as stop, \
                mock.patch.object(cc, "classifier_start", return_value="running") as start, \
                mock.patch("time.sleep"):
            message = classifier_restart(_base_cfg(), "/opt/llama-server")
        stop.assert_called_once()
        start.assert_called_once()
        self.assertEqual(message, "running")


class TestClassifierTestProbe(unittest.TestCase):
    def test_probe_ok(self):
        payload = json.dumps({"answers": {"route": "billing", "urgent": "no"},
                              "usage": {"total_tokens": 12}, "model": "ModelA"}).encode()
        with mock.patch("urllib.request.urlopen",
                        return_value=_fake_urlopen_response(payload)) as urlopen:
            result = classifier_test_probe(_base_cfg())
        self.assertTrue(result["ok"])
        self.assertIsInstance(result["latency_ms"], int)
        self.assertGreaterEqual(result["latency_ms"], 0)
        self.assertEqual(result["model"], "ModelA")
        self.assertEqual(result["answers"]["route"], "billing")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:8092/v1/systemone")
        body = json.loads(request.data.decode("utf-8"))
        self.assertIn("state", body)
        questions = body["questions"]
        types = {q["type"] for q in questions.values()}
        self.assertIn("choice", types)
        self.assertIn("noul", types)

    def test_probe_connection_error_raises(self):
        with mock.patch("urllib.request.urlopen",
                        side_effect=urllib.error.URLError("connection refused")):
            with self.assertRaises(RuntimeError) as ctx:
                classifier_test_probe(_base_cfg())
        self.assertIn("connection refused", str(ctx.exception))

    def test_probe_bad_json_raises(self):
        with mock.patch("urllib.request.urlopen",
                        return_value=_fake_urlopen_response(b"<html>")):
            with self.assertRaises(RuntimeError):
                classifier_test_probe(_base_cfg())


class TestOpenChamberSync(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_dir_from_env(self):
        with mock.patch.dict(os.environ, {"OPENCHAMBER_DATA_DIR": str(self.home / "oc")}):
            self.assertEqual(default_openchamber_dir(), self.home / "oc")

    def test_default_dir_falls_back_to_config(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(Path, "home", return_value=self.home):
            self.assertEqual(default_openchamber_dir(), self.home / ".config" / "openchamber")

    def test_sync_writes_both_files_atomically(self):
        target = self.home / "oc"
        paths = sync_openchamber_classifier("http://127.0.0.1:8092/v1/systemone", "ModelA",
                                            openchamber_dir=target)
        self.assertEqual(len(paths), 2)
        endpoint = json.loads(paths[0].read_text(encoding="utf-8"))
        classification = json.loads(paths[1].read_text(encoding="utf-8"))
        self.assertEqual(endpoint, {"version": 1,
                                    "endpoint": {"url": "http://127.0.0.1:8092/v1/systemone",
                                                 "model": "ModelA"}})
        self.assertEqual(classification, {"version": 1, "source": "custom"})
        self.assertEqual(paths[0].name, "classifier-endpoint.json")
        self.assertEqual(paths[1].name, "classification.json")
        leftovers = [p.name for p in target.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_sync_creates_missing_dir(self):
        target = self.home / "deep" / "nested" / "oc"
        sync_openchamber_classifier("http://127.0.0.1:8092", "M", openchamber_dir=target)
        self.assertTrue((target / "classifier-endpoint.json").is_file())


class TestDiscoverWslClassifierModels(unittest.TestCase):
    def test_returns_parsed_json(self):
        payload = json.dumps([{"label": "ModelA", "name": "ModelA-Q4_K_M", "kind": "instant",
                               "gguf_path": "/root/models/ModelA-GGUF/ModelA-Q4_K_M.gguf",
                               "config_dir": "/root/models/ModelA",
                               "mmproj_path": "", "size_gib": 2.5}]).encode()
        with mock.patch("subprocess.run",
                        return_value=SimpleNamespace(returncode=0, stdout=payload, stderr=b"")):
            models = discover_wsl_classifier_models("Ubuntu", "~/models")
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["kind"], "instant")

    def test_command_shape_and_timeout(self):
        with mock.patch("subprocess.run",
                        return_value=SimpleNamespace(returncode=0, stdout=b"[]", stderr=b"")) as run:
            discover_wsl_classifier_models("Ubuntu", "~/models")
        args = run.call_args.args[0]
        self.assertEqual(args[:4], ["wsl", "-d", "Ubuntu", "--"])
        self.assertEqual(args[4], "python3")
        self.assertEqual(args[5], "-c")
        self.assertEqual(run.call_args.kwargs.get("timeout"), 5)

    def test_no_window_on_windows(self):
        with mock.patch.object(cc, "IS_WINDOWS", True), \
                mock.patch("subprocess.run",
                           return_value=SimpleNamespace(returncode=0, stdout=b"[]", stderr=b"")) as run:
            discover_wsl_classifier_models("Ubuntu")
        self.assertEqual(run.call_args.kwargs.get("creationflags"),
                         getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def test_wsl_missing_returns_empty(self):
        with mock.patch("subprocess.run", side_effect=FileNotFoundError("no wsl")):
            self.assertEqual(discover_wsl_classifier_models("Ubuntu"), [])

    def test_timeout_returns_empty(self):
        with mock.patch("subprocess.run",
                        side_effect=subprocess.TimeoutExpired(cmd="wsl", timeout=5)):
            self.assertEqual(discover_wsl_classifier_models("Ubuntu"), [])

    def test_bad_json_returns_empty(self):
        with mock.patch("subprocess.run",
                        return_value=SimpleNamespace(returncode=0, stdout=b"not json", stderr=b"")):
            self.assertEqual(discover_wsl_classifier_models("Ubuntu"), [])

    def test_nonzero_exit_returns_empty(self):
        with mock.patch("subprocess.run",
                        return_value=SimpleNamespace(returncode=1, stdout=b"", stderr=b"err")):
            self.assertEqual(discover_wsl_classifier_models("Ubuntu"), [])


class TestSettingsStoreClassifierIntegration(unittest.TestCase):
    """Task 1 integration: SettingsStore must carry and merge classifier settings."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_defaults_include_classifier(self):
        import launcher_core
        store = launcher_core.SettingsStore(Path(self.tmp.name) / "settings.json")
        self.assertIn("classifier", store.defaults())
        self.assertEqual(store.defaults()["classifier"], default_classifier_settings())

    def test_load_merges_new_keys_into_old_classifier(self):
        import launcher_core
        path = Path(self.tmp.name) / "settings.json"
        _write(path, json.dumps({
            "profile": "demo",
            "classifier": {"backend": "llamacpp", "port": "9000"},
        }))
        store = launcher_core.SettingsStore(path)
        loaded = store.load()
        classifier = loaded["classifier"]
        self.assertEqual(classifier["backend"], "llamacpp")
        self.assertEqual(classifier["port"], "9000")
        # keys added after this settings.json was written must come from defaults
        self.assertEqual(classifier["think_gate"], default_classifier_settings()["think_gate"])
        self.assertEqual(set(classifier), EXPECTED_SETTING_KEYS)

    def test_load_without_classifier_key_gets_defaults(self):
        import launcher_core
        path = Path(self.tmp.name) / "settings.json"
        _write(path, json.dumps({"profile": "demo"}))
        loaded = launcher_core.SettingsStore(path).load()
        self.assertEqual(loaded["classifier"], default_classifier_settings())

    def test_save_load_roundtrip_preserves_classifier(self):
        import launcher_core
        path = Path(self.tmp.name) / "settings.json"
        store = launcher_core.SettingsStore(path)
        settings = store.load()
        settings["classifier"]["backend"] = "prism"
        store.save(settings)
        reloaded = store.load()
        self.assertEqual(reloaded["classifier"]["backend"], "prism")
        self.assertEqual(set(reloaded["classifier"]), EXPECTED_SETTING_KEYS)


if __name__ == "__main__":
    unittest.main()