"""classifier_core.py — StartLux-Decision classifier lifecycle for LlamaServerLauncher.

Task 1 of the Classifiers tab plan: settings defaults, model discovery, command
builders and the start/stop/restart/probe lifecycle for the three classifier
backends ("llamacpp" = stock llama-server + startlux-decide, "prism" and
"prism-wsl" = StartLux-Prism).

Conventions mirror launcher_core.py:
- standard library only (PyInstaller bundles cleanly on Windows and Linux),
- JSON-serializable dict settings, no third-party deps,
- CREATE_NO_WINDOW on Windows / start_new_session on POSIX for spawned children,
- never kill a process whose identity does not match what we started.

Decision-kind detection follows the real StartLux-Decision schema verified
against the model folders: decision_config.json carries "format" and, for the
Instant variants, "prompt_attention": "bidirectional" (config.json carries the
same signal as "jev_prompt_attention"). AutoThink folders are causal with the
lodestar format; classic v1 folders use format "StartLux-Decision-v1".

No personal usernames, machine names or LAN IPs appear anywhere in this module.
"""
from __future__ import annotations

import base64
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"

CLASSIFIER_BACKENDS = ("llamacpp", "prism", "prism-wsl")

# decision_config.json schema markers (see module docstring).
V1_FORMAT = "StartLux-Decision-v1"
DECISION_CONFIG_NAME = "decision_config.json"
MAIN_CONFIG_NAME = "config.json"

PRISM_PIDFILE_NAME = "prism-classifier.pid"
PRISM_LOG_NAME = "prism-classifier.log"
PRISM_WSL_CACHE_DIR = "~/.cache/llama-server-launcher"

# Lightweight /v1/systemone probe: a billing-vs-technical choice plus an
# urgent predicate (the two question types the TypeSafe API supports).
PROBE_BODY = {
    "state": {"note": "classifier self-test"},
    "questions": {
        "route": {
            "type": "choice",
            "instructions": "Is this request about billing or technical support?",
            "criteria": {
                "billing": "money, invoices, refunds, payments",
                "technical": "software, hardware, bugs, setup",
            },
        },
        "urgent": {"type": "noul", "instructions": "Is this request urgent?"},
    },
}


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def default_classifier_settings() -> dict:
    """Pure, deterministic defaults for the classifier settings block."""
    return {
        "backend": "prism-wsl" if IS_WINDOWS else "llamacpp",
        "model_root": "",
        "selected_model": "",
        "gguf_path": "",
        "config_dir": "",
        "mmproj_path": "",
        "enable_vision": False,
        "host": "0.0.0.0",
        "port": "8092" if IS_WINDOWS else "8091",
        "backend_port": "8093",
        "decide_executable": "",
        "ctx_size": "16384",
        "gpu_layers": "99",
        "flash_attn": "auto",
        "vk_device": "",
        "device": "",
        "think_gate": "0.6",
        "think_budget": "4096",
        "extra_args": "",
        # Prism-specific
        "wsl_distro": "Ubuntu",
        "prism_dir": "~/src/StartLux-Prism",
        "prism_venv": "~/src/StartLux-Prism/.venv",
        "prism_model_root": "~/models",
        "precision": "w4a8",
        "max_tokens": "2048",
        "prefix_cache": "0",
        "mem_fraction": "0.95",
        "kv_fp8": False,
        # Lifecycle & safety
        "stop_main_server_first": False,
        "stop_on_close": True,
    }


# ---------------------------------------------------------------------------
# Small helpers (mirrors launcher_core.py style)
# ---------------------------------------------------------------------------

def _cfg_str(cfg: dict, key: str) -> str:
    return str(cfg.get(key) or "").strip()


def _cfg_int(cfg: dict, key: str, default: int = 0) -> int:
    try:
        return int(str(cfg.get(key) or "").strip())
    except (TypeError, ValueError):
        return default


def _probe_host(host) -> str:
    value = str(host or "").strip().lower()
    if value in ("", "0.0.0.0", "::", "*"):
        return "127.0.0.1"
    return value


def _port_is_listening(port: int, host: str = "127.0.0.1") -> bool:
    """Same probe as launcher_core._port_is_listening."""
    if not port:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, int(port))) == 0


def _pid_alive(pid: int, distro: str = "") -> bool:
    """True when `pid` exists — inside WSL when `distro` is given."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if distro:
        try:
            return _wsl_bash(distro, f"kill -0 {pid}", timeout=5).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    if IS_WINDOWS:
        try:
            result = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                capture_output=True, timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            text = result.stdout.decode("utf-8", errors="replace")
            return str(pid) in text and "No tasks" not in text
        except (OSError, subprocess.SubprocessError):
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, but owned by someone else
    except OSError:
        return False


def _process_cmdline(pid: int, distro: str = "") -> str:
    """Full command line of `pid` ("" when unreadable). Used to verify
    identity before terminating — we never kill unrelated processes."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return ""
    if pid <= 0:
        return ""
    if distro:
        try:
            result = _wsl_bash(distro, f"ps -p {pid} -o args=", timeout=5)
            return result.stdout.decode("utf-8", errors="replace").strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    if IS_WINDOWS:
        try:
            query = f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command", query],
                capture_output=True, timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return result.stdout.decode("utf-8", errors="replace").strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return raw.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def _terminate_pid(pid: int) -> None:
    """Terminate a process we started. Verified identity is checked by callers."""
    if not pid:
        return
    if IS_WINDOWS:
        subprocess.run(["taskkill", "/PID", str(int(pid)), "/F"],
                       capture_output=True, timeout=10,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return
    try:
        os.kill(int(pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        return
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and _pid_alive(pid):
        time.sleep(0.2)
    if _pid_alive(pid):
        try:
            os.kill(int(pid), signal.SIGKILL)
        except OSError:
            pass


def _safe_terminate(pid: int) -> None:
    """Best-effort cleanup of a child we spawned ourselves (never raises)."""
    try:
        if pid and _pid_alive(pid):
            _terminate_pid(pid)
    except (OSError, ValueError):
        pass


def _spawn_detached(cmd: list, env_extra: dict, log_path: Path) -> subprocess.Popen:
    """Start a child detached from the app, logging to `log_path`."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **(env_extra or {})}
    log = open(log_path, "ab")
    try:
        kwargs = {"stdin": subprocess.DEVNULL, "stdout": log,
                  "stderr": subprocess.STDOUT, "env": env}
        if IS_WINDOWS:
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True
        return subprocess.Popen(cmd, **kwargs)
    finally:
        log.close()  # the child keeps its own inherited fd


def _wait_for_port(proc, port: int, timeout: float, log_path: Path,
                   host: str = "127.0.0.1", fail_on_timeout: bool = True) -> bool:
    """Wait for `port` to listen. Fails fast with the log tail when `proc`
    exits. Returns False on timeout when `fail_on_timeout` is False."""
    deadline = time.monotonic() + timeout
    while True:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"process exited with code {proc.returncode}: {_log_tail(log_path)}")
        if _port_is_listening(port, host):
            return True
        if time.monotonic() >= deadline:
            if fail_on_timeout:
                raise RuntimeError(
                    f"timed out after {timeout}s waiting for port {port} on {host}: "
                    f"{_log_tail(log_path)}")
            return False
        time.sleep(0.5)


def _log_tail(path: Path, lines: int = 20, limit: int = 600) -> str:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    tail = "\n".join(text.splitlines()[-lines:])
    return tail[-limit:]


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None


def _write_atomic_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _shell_path(path: str) -> str:
    """Quote a POSIX path for `bash -lc`, keeping a leading `~/` expandable
    by the shell (inside WSL or locally)."""
    path = str(path)
    if path == "~":
        return "~"
    if path.startswith("~/"):
        return "~/" + shlex.quote(path[2:])
    return shlex.quote(path)


def _classifier_cache_dir() -> Path:
    return Path.home() / ".cache" / "llama-server-launcher"


def _classifier_state_path() -> Path:
    return Path.home() / ".config" / "llama-server-launcher" / "classifier-pids.json"


def _read_state() -> dict:
    data = _read_json(_classifier_state_path())
    return data if isinstance(data, dict) else {}


def _write_state(state: dict) -> None:
    path = _classifier_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic_json(path, state)


def _clear_state() -> None:
    try:
        _classifier_state_path().unlink()
    except OSError:
        pass


def _wsl_bash(distro: str, script: str, timeout: float = 10) -> subprocess.CompletedProcess:
    kwargs = {"capture_output": True, "timeout": timeout}
    if IS_WINDOWS:
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(["wsl", "-d", str(distro), "--", "bash", "-lc", script], **kwargs)


def _wsl_read_pidfile(distro: str, name: str = PRISM_PIDFILE_NAME) -> int | None:
    script = f"cat {PRISM_WSL_CACHE_DIR}/{name} 2>/dev/null"
    try:
        result = _wsl_bash(distro, script, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    text = result.stdout.decode("utf-8", errors="replace").strip() if result.stdout else ""
    try:
        return int(text.split()[0])
    except (ValueError, IndexError):
        return None


# ---------------------------------------------------------------------------
# Decision kind detection
# ---------------------------------------------------------------------------

def _normalize_kind(value) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip().lower()
    if text == "instant":
        return "instant"
    if text in ("auto", "auto_think", "authtink"):
        return "auto_think"
    if text == "v1":
        return "v1"
    return ""


def read_decision_kind(config_dir) -> str:
    """Classify a model folder as "instant", "auto_think", "v1" or "unknown".

    Mirrors startlux_decide.modelcfg.ModelFolder.kind, verified against the
    real decision_config.json schema:
    - explicit "kind"/"mode"/"thinking" keys win when present;
    - "prompt_attention": "bidirectional" (decision_config.json, falling back
      to config.json "jev_prompt_attention") marks an Instant folder;
    - format "StartLux-Decision-v1" without an auto_think block is "v1";
    - any other causal folder (e.g. the lodestar v1.1 AutoThink folders) is
      "auto_think"; missing/invalid config is "unknown".
    """
    config_dir = Path(str(config_dir)) if config_dir else Path("")
    cfg = _read_json(config_dir / DECISION_CONFIG_NAME)
    if not isinstance(cfg, dict):
        return "unknown"
    for key in ("kind", "mode"):
        normalized = _normalize_kind(cfg.get(key))
        if normalized:
            return normalized
    if cfg.get("thinking") is True:
        return "auto_think"
    attention = str(cfg.get("prompt_attention") or "").strip().lower()
    if not attention:
        main = _read_json(config_dir / MAIN_CONFIG_NAME)
        if isinstance(main, dict):
            attention = str(main.get("jev_prompt_attention") or "").strip().lower()
    if attention == "bidirectional":
        return "instant"
    fmt = str(cfg.get("format") or "").strip()
    if fmt == V1_FORMAT and "auto_think" not in cfg:
        return "v1"
    if "auto_think" in cfg:
        return "auto_think"
    if fmt:
        return "auto_think"
    return "unknown"


# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------

def _find_config_dir(gguf_dir: Path) -> Path | None:
    """Locate the decision_config.json for a GGUF directory: co-located, or in
    a sibling whose name is the GGUF folder with "-GGUF" stripped."""
    if (gguf_dir / DECISION_CONFIG_NAME).is_file():
        return gguf_dir
    name = gguf_dir.name
    if name.upper().endswith("-GGUF"):
        sibling = gguf_dir.parent / name[:-5]
        if (sibling / DECISION_CONFIG_NAME).is_file():
            return sibling
    return None


def _find_mmproj(gguf_dir: Path) -> Path | None:
    candidates = [p for p in gguf_dir.glob("*.gguf")
                  if p.name.lower().startswith("mmproj")]
    return sorted(candidates)[0] if candidates else None


def _size_gib(path: Path) -> float:
    try:
        return round(path.stat().st_size / (1024 ** 3), 2)
    except OSError:
        return 0.0


def _display_label(config_dir: Path) -> str:
    label = config_dir.name
    if label.upper().endswith("-GGUF"):
        label = label[:-5]
    return label


def discover_classifier_models(roots) -> list[dict]:
    """Find every classifier GGUF under `roots` (a path or list of paths).

    A GGUF qualifies when a decision_config.json is co-located with it or sits
    in the sibling "-GGUF"-stripped folder. mmproj*.gguf files are never
    primary models but are auto-detected as mmproj_path. Entries are
    deduplicated and sorted by label then size (largest first).
    """
    if isinstance(roots, (str, Path)):
        roots = [roots]
    seen: set[str] = set()
    models: list[dict] = []
    for root in roots or []:
        root_path = Path(str(root)).expanduser()
        if not root_path.is_dir():
            continue
        for gguf in sorted(root_path.rglob("*.gguf")):
            if gguf.name.lower().startswith("mmproj"):
                continue
            key = os.path.normcase(os.path.abspath(str(gguf)))
            if key in seen:
                continue
            seen.add(key)
            config_dir = _find_config_dir(gguf.parent)
            if config_dir is None:
                continue
            mmproj = _find_mmproj(gguf.parent)
            models.append({
                "label": _display_label(config_dir),
                "name": gguf.stem,
                "kind": read_decision_kind(config_dir),
                "gguf_path": str(gguf),
                "config_dir": str(config_dir),
                "mmproj_path": str(mmproj) if mmproj else "",
                "size_gib": _size_gib(gguf),
            })
    models.sort(key=lambda m: (m["label"], -m["size_gib"]))
    return models


def _wsl_discovery_script(wsl_root: str) -> str:
    """Pure-stdlib Python that mirrors discover_classifier_models inside WSL."""
    return f'''
import json, os
from pathlib import Path

root = Path({wsl_root!r}).expanduser()
models = []
seen = set()
if root.is_dir():
    for gguf in sorted(root.rglob("*.gguf")):
        if gguf.name.lower().startswith("mmproj"):
            continue
        key = os.path.normcase(os.path.abspath(str(gguf)))
        if key in seen:
            continue
        seen.add(key)
        gguf_dir = gguf.parent
        config_dir = None
        if (gguf_dir / "decision_config.json").is_file():
            config_dir = gguf_dir
        else:
            dname = gguf_dir.name
            if dname.upper().endswith("-GGUF"):
                sibling = gguf_dir.parent / dname[:-5]
                if (sibling / "decision_config.json").is_file():
                    config_dir = sibling
        if config_dir is None:
            continue
        kind = "unknown"
        try:
            cfg = json.loads((config_dir / "decision_config.json").read_text(encoding="utf-8"))
            attention = str(cfg.get("prompt_attention") or "").strip().lower()
            if not attention:
                main_path = config_dir / "config.json"
                if main_path.is_file():
                    main = json.loads(main_path.read_text(encoding="utf-8"))
                    attention = str(main.get("jev_prompt_attention") or "").strip().lower()
            if attention == "bidirectional":
                kind = "instant"
            else:
                fmt = str(cfg.get("format") or "").strip()
                if fmt == "StartLux-Decision-v1" and "auto_think" not in cfg:
                    kind = "v1"
                elif fmt or "auto_think" in cfg:
                    kind = "auto_think"
        except (OSError, ValueError):
            kind = "unknown"
        mmproj = ""
        for candidate in sorted(gguf_dir.glob("*.gguf")):
            if candidate.name.lower().startswith("mmproj"):
                mmproj = str(candidate)
                break
        try:
            size = gguf.stat().st_size
        except OSError:
            size = 0
        label = config_dir.name
        if label.upper().endswith("-GGUF"):
            label = label[:-5]
        models.append({{"label": label, "name": gguf.stem, "kind": kind,
                       "gguf_path": str(gguf), "config_dir": str(config_dir),
                       "mmproj_path": mmproj, "size_gib": round(size / (1024 ** 3), 2)}})
models.sort(key=lambda m: (m["label"], -m["size_gib"]))
print(json.dumps(models))
'''


def discover_wsl_classifier_models(distro: str = "Ubuntu", wsl_root: str = "~/models") -> list[dict]:
    """Discover classifier models inside a WSL distro. Returns [] gracefully
    when WSL is missing, times out, or fails."""
    script = _wsl_discovery_script(str(wsl_root))
    wrapper = "import base64;exec(base64.b64decode(" + repr(base64.b64encode(script.encode("utf-8")).decode("ascii")) + "))"
    kwargs = {"capture_output": True, "timeout": 5}
    if IS_WINDOWS:
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(["wsl", "-d", str(distro), "--", "python3", "-c", wrapper], **kwargs)
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    try:
        data = json.loads(result.stdout.decode("utf-8", errors="replace"))
    except (ValueError, AttributeError):
        return []
    if not isinstance(data, list):
        return []
    return [m for m in data if isinstance(m, dict)]


# ---------------------------------------------------------------------------
# Executable discovery & environment
# ---------------------------------------------------------------------------

def find_decide_executable(configured: str = "") -> str:
    """Locate startlux-decide: configured path, PATH, then ~/.venvs."""
    configured = str(configured or "").strip()
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(configured)
        if found:
            return found
    found = shutil.which("startlux-decide")
    if found:
        return found
    venv = Path.home() / ".venvs" / "startlux-decide"
    for candidate in (venv / "bin" / "startlux-decide",
                      venv / "Scripts" / "startlux-decide.exe"):
        if candidate.is_file():
            return str(candidate)
    return ""


def detect_llama_env_vk_device() -> str:
    """Read GGML_VK_VISIBLE_DEVICES from ~/.config/llama/env (Linux convention)."""
    env_file = Path.home() / ".config" / "llama" / "env"
    try:
        text = env_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("GGML_VK_VISIBLE_DEVICES="):
            value = line.split("=", 1)[1].strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            return value.strip()
    return ""


# ---------------------------------------------------------------------------
# Validation & command builders
# ---------------------------------------------------------------------------

def _parse_port(value) -> int | None:
    try:
        port = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return port if 1 <= port <= 65535 else None


def _parse_int(value) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _parse_float(value) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def validate_classifier_config(cfg: dict, llama_server_path: str = "") -> list[str]:
    """Return a list of human-readable problems (empty list = valid).

    Pure and platform-independent: required fields and ranges are checked,
    but file existence is not (WSL paths are not locally visible, and the
    caller supplies already-discovered paths).
    """
    errors: list[str] = []
    backend = str(cfg.get("backend") or "").strip()
    if backend not in CLASSIFIER_BACKENDS:
        errors.append(f"Unknown backend {backend!r}; expected one of: {', '.join(CLASSIFIER_BACKENDS)}.")
        return errors
    if not str(cfg.get("host") or "").strip():
        errors.append("Host is required.")
    port = _parse_port(cfg.get("port"))
    backend_port = _parse_port(cfg.get("backend_port"))
    if port is None:
        errors.append(f"Invalid port {cfg.get('port')!r}; expected an integer 1-65535.")
    if backend_port is None:
        errors.append(f"Invalid backend port {cfg.get('backend_port')!r}; expected an integer 1-65535.")
    if port is not None and backend_port is not None and backend == "llamacpp" and port == backend_port:
        errors.append("Classifier port and backend port must differ for the llamacpp backend.")
    if not str(cfg.get("gguf_path") or "").strip():
        errors.append("A classifier GGUF model must be selected.")
    if backend == "llamacpp":
        if not str(llama_server_path or "").strip():
            errors.append("llama-server executable is required for the llamacpp backend.")
        decide = str(cfg.get("decide_executable") or "").strip()
        if decide and not Path(decide).expanduser().is_file() and not shutil.which(decide):
            errors.append(f"startlux-decide executable not found: {decide}")
    ctx_size = _parse_int(cfg.get("ctx_size"))
    if ctx_size is None or ctx_size <= 0:
        errors.append("Context size must be a positive integer.")
    gpu_layers = _parse_int(cfg.get("gpu_layers"))
    if gpu_layers is None or gpu_layers < -1:
        errors.append("GPU layers must be an integer >= -1.")
    max_tokens = _parse_int(cfg.get("max_tokens"))
    if max_tokens is None or max_tokens < 0:
        errors.append("Max tokens must be an integer >= 0.")
    prefix_cache = _parse_int(cfg.get("prefix_cache"))
    if prefix_cache is None or prefix_cache < 0:
        errors.append("Prefix cache must be an integer >= 0.")
    mem_fraction = _parse_float(cfg.get("mem_fraction"))
    if mem_fraction is None or not (0.0 < mem_fraction <= 1.0):
        errors.append("Memory fraction must be in (0, 1].")
    flash_attn = str(cfg.get("flash_attn") or "").strip().lower()
    if flash_attn and flash_attn not in ("auto", "on", "off"):
        errors.append("Flash attention must be auto, on or off.")
    precision = str(cfg.get("precision") or "").strip().lower()
    if precision not in ("w4a8", "int8", "bf16"):
        errors.append("Precision must be w4a8, int8 or bf16.")
    think_gate = str(cfg.get("think_gate") or "").strip()
    if think_gate:
        gate = _parse_float(think_gate)
        if gate is None or not (0.0 <= gate <= 1.0):
            errors.append("Think gate must be in [0, 1].")
    think_budget = str(cfg.get("think_budget") or "").strip()
    if think_budget:
        budget = _parse_int(think_budget)
        if budget is None or budget < 0:
            errors.append("Think budget must be an integer >= 0.")
    return errors


def build_llamacpp_backend_command(llama_server_path: str, cfg: dict, kind: str) -> tuple[list[str], dict[str, str]]:
    """Command + env for the internal llama-server serving the classifier GGUF."""
    ctx_size = _cfg_str(cfg, "ctx_size")
    cmd = [
        str(llama_server_path),
        "-m", _cfg_str(cfg, "gguf_path"),
        "--host", "127.0.0.1",
        "--port", str(_cfg_int(cfg, "backend_port", 0)),
        "-ngl", _cfg_str(cfg, "gpu_layers"),
        "-c", ctx_size,
    ]
    if str(kind or "").strip().lower() == "instant":
        # Instant models need non-causal bidirectional prompt attention; stock
        # llama-server only does that with a single parallel slot, no ctx
        # checkpoints, and batch/ubatch covering the whole prompt.
        cmd += ["--parallel", "1", "--ctx-checkpoints", "0",
                "--batch-size", ctx_size, "--ubatch-size", ctx_size]
    mmproj_path = _cfg_str(cfg, "mmproj_path")
    if cfg.get("enable_vision") and mmproj_path:
        cmd += ["--mmproj", mmproj_path, "--image-min-tokens", "64", "--image-max-tokens", "1024"]
    flash_attn = _cfg_str(cfg, "flash_attn")
    if flash_attn:
        cmd += ["--flash-attn", flash_attn]
    device = _cfg_str(cfg, "device")
    if device:
        cmd += ["-dev", device]
    extra_args = _cfg_str(cfg, "extra_args")
    if extra_args:
        cmd += shlex.split(extra_args)
    env: dict[str, str] = {}
    vk_device = _cfg_str(cfg, "vk_device") or detect_llama_env_vk_device()
    if vk_device:
        env["GGML_VK_VISIBLE_DEVICES"] = vk_device
    return cmd, env


def build_startlux_decide_command(decide_exe: str, cfg: dict, kind: str) -> tuple[list[str], dict[str, str]]:
    """Command + env for startlux-decide serve fronting the llama-server backend."""
    config_dir = _cfg_str(cfg, "config_dir")
    model_name = _cfg_str(cfg, "selected_model") or Path(config_dir).name
    cmd = [
        str(decide_exe),
        "serve",
        "--model", config_dir,
        "--backend", "llamacpp",
        "--llamacpp-url", f"http://127.0.0.1:{_cfg_int(cfg, 'backend_port', 0)}",
        "--host", _cfg_str(cfg, "host"),
        "--port", _cfg_str(cfg, "port"),
        "--name", model_name,
    ]
    if not cfg.get("enable_vision") or not _cfg_str(cfg, "mmproj_path"):
        cmd.append("--no-images")
    think_gate = _cfg_str(cfg, "think_gate")
    if think_gate:
        cmd += ["--gate", think_gate]
    think_budget = _cfg_str(cfg, "think_budget")
    if think_budget:
        cmd += ["--think-budget", think_budget]
    env: dict[str, str] = {}
    if str(kind or "").strip().lower() == "instant":
        # The llamacpp backend needs this for non-causal context on a stock
        # llama-server (started with --parallel 1 --ctx-checkpoints 0).
        env["STARTLUX_LLAMACPP_BIDIR"] = "server"
    return cmd, env


def build_prism_shell_command(cfg: dict) -> str:
    """POSIX shell command invoking StartLux-Prism's server with our settings.

    Flags match startlux_prism.server's argument parser (verified against the
    launcher script): --gguf, --model-dir, --precision, --mmproj none|path,
    --host, --port, --mem-fraction, --prefix-cache, --max-tokens, --kv-fp8.
    Leading "~/..." paths stay expandable by bash (inside WSL or locally).
    """
    venv_python = _shell_path(_cfg_str(cfg, "prism_venv") + "/bin/python")
    gguf_path = _shell_path(_cfg_str(cfg, "gguf_path"))
    model_dir = _cfg_str(cfg, "config_dir") or _cfg_str(cfg, "prism_model_root")
    mmproj_path = _cfg_str(cfg, "mmproj_path")
    mmproj_arg = mmproj_path if (cfg.get("enable_vision") and mmproj_path) else "none"
    parts = [
        venv_python,
        "-m", "startlux_prism.server",
        "--gguf", gguf_path,
        "--model-dir", _shell_path(model_dir),
        "--precision", _cfg_str(cfg, "precision"),
        "--mmproj", _shell_path(mmproj_arg),
        "--host", _cfg_str(cfg, "host"),
        "--port", _cfg_str(cfg, "port"),
        "--mem-fraction", _cfg_str(cfg, "mem_fraction"),
        "--prefix-cache", _cfg_str(cfg, "prefix_cache"),
        "--max-tokens", _cfg_str(cfg, "max_tokens"),
    ]
    if cfg.get("kv_fp8"):
        parts.append("--kv-fp8")
    return " ".join(parts)


def build_prism_wsl_command(cfg: dict) -> list[str]:
    """Wrap the Prism shell command for `wsl -d <distro> -- bash -lc`."""
    return ["wsl", "-d", _cfg_str(cfg, "wsl_distro") or "Ubuntu",
            "--", "bash", "-lc", build_prism_shell_command(cfg)]


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

def classifier_endpoint_url(cfg: dict) -> str:
    """Public TypeSafe endpoint (probe host normalized to loopback)."""
    return f"http://{_probe_host(cfg.get('host'))}:{_cfg_str(cfg, 'port')}/v1/systemone"


def _classifier_base_url(cfg: dict) -> str:
    return f"http://{_probe_host(cfg.get('host'))}:{_cfg_str(cfg, 'port')}"


def _http_get_json(url: str, timeout: float):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = response.read()
        parsed = json.loads(data.decode("utf-8", errors="replace"))
        return parsed if isinstance(parsed, dict) else None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def classifier_health(cfg: dict, timeout: float = 2.0) -> dict:
    """GET /health, falling back to /v1/models for the model name.

    Never raises — returns {} when the classifier is unreachable.
    """
    base = _classifier_base_url(cfg)
    health = _http_get_json(base + "/health", timeout)
    result = dict(health) if isinstance(health, dict) else {}
    if not result.get("model"):
        models = _http_get_json(base + "/v1/models", timeout)
        if isinstance(models, dict):
            entries = models.get("models")
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict) and entry.get("name"):
                        result["model"] = str(entry["name"])
                        break
    return result


def _read_prism_pid(cfg: dict) -> int | None:
    backend = str(cfg.get("backend") or "")
    if backend == "prism-wsl":
        return _wsl_read_pidfile(_cfg_str(cfg, "wsl_distro") or "Ubuntu")
    pidfile = _classifier_cache_dir() / PRISM_PIDFILE_NAME
    try:
        text = pidfile.read_text(encoding="utf-8", errors="replace").strip()
        return int(text.split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _classifier_is_managed(cfg: dict) -> bool:
    """True when this app tracks a live process for the configured classifier."""
    backend = str(cfg.get("backend") or "")
    port = _cfg_int(cfg, "port", 0)
    if backend == "llamacpp":
        state = _read_state()
        if state.get("port") != port:
            return False
        for key in ("decide_pid", "llama_server_pid"):
            pid = state.get(key)
            if isinstance(pid, int) and _pid_alive(pid):
                return True
        return False
    if backend in ("prism", "prism-wsl"):
        distro = _cfg_str(cfg, "wsl_distro") or "Ubuntu" if backend == "prism-wsl" else ""
        pid = _read_prism_pid(cfg)
        return bool(pid) and _pid_alive(pid, distro)
    return False


def classifier_status(cfg: dict) -> dict:
    """State of the classifier endpoint — managed processes AND externally
    started instances (e.g. a Prism service) are both reported."""
    port = _cfg_int(cfg, "port", 0)
    listening = bool(port) and _port_is_listening(port, _probe_host(cfg.get("host")))
    health = classifier_health(cfg) if listening else {}
    return {
        "state": "running" if listening else "stopped",
        "endpoint": classifier_endpoint_url(cfg),
        "listening": listening,
        "model": str(health.get("model") or ""),
        "kind": str(health.get("kind") or ""),
        "images": health.get("images"),
        "backend": str(cfg.get("backend") or ""),
        "managed": _classifier_is_managed(cfg),
    }


def _notify(log_callback, message: str) -> None:
    if log_callback:
        try:
            log_callback(message)
        except Exception:
            pass


def classifier_start(cfg: dict, llama_server_path: str = "", log_callback=None) -> str:
    """Start the classifier for the configured backend. Returns a status
    message; raises RuntimeError with a clear reason on refusal/failure."""
    backend = str(cfg.get("backend") or "")
    if backend not in CLASSIFIER_BACKENDS:
        raise RuntimeError(f"Unknown classifier backend {backend!r}.")
    port = _cfg_int(cfg, "port", 0)
    if not port:
        raise RuntimeError("Classifier port is not set.")
    probe_host = _probe_host(cfg.get("host"))
    if _port_is_listening(port, probe_host):
        raise RuntimeError(
            f"Classifier port {port} is already in use on {probe_host}; stop it first.")
    if not _cfg_str(cfg, "gguf_path"):
        raise RuntimeError("Select a classifier GGUF model before starting.")
    _notify(log_callback, f"Starting classifier ({backend}) on {probe_host}:{port}...")

    if backend == "llamacpp":
        return _start_llamacpp(cfg, llama_server_path, log_callback)
    return _start_prism(cfg, log_callback)


def _start_llamacpp(cfg: dict, llama_server_path: str, log_callback) -> str:
    llama_server_path = str(llama_server_path or "").strip()
    if not llama_server_path:
        raise RuntimeError("llama-server executable is required for the llamacpp backend.")
    port = _cfg_int(cfg, "port", 0)
    backend_port = _cfg_int(cfg, "backend_port", 0)
    if not backend_port or backend_port == port:
        raise RuntimeError("Backend port must be set and differ from the classifier port.")
    decide_exe = find_decide_executable(_cfg_str(cfg, "decide_executable"))
    if not decide_exe:
        raise RuntimeError(
            "startlux-decide executable not found; install startlux-decide or set its path.")
    if _port_is_listening(backend_port, "127.0.0.1"):
        raise RuntimeError(f"Backend port {backend_port} is already in use.")

    kind = read_decision_kind(_cfg_str(cfg, "config_dir"))
    cache = _classifier_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)

    backend_cmd, backend_env = build_llamacpp_backend_command(llama_server_path, cfg, kind)
    backend_log = cache / "classifier-llamacpp.log"
    backend_proc = _spawn_detached(backend_cmd, backend_env, backend_log)
    try:
        _wait_for_port(backend_proc, backend_port, 30, backend_log, "127.0.0.1")
    except RuntimeError:
        _safe_terminate(backend_proc.pid)
        raise

    decide_cmd, decide_env = build_startlux_decide_command(decide_exe, cfg, kind)
    decide_log = cache / "classifier-decide.log"
    decide_proc = _spawn_detached(decide_cmd, decide_env, decide_log)
    try:
        _wait_for_port(decide_proc, port, 30, decide_log, _probe_host(cfg.get("host")))
    except RuntimeError:
        _safe_terminate(decide_proc.pid)
        _safe_terminate(backend_proc.pid)
        raise

    _write_state({
        "backend": "llamacpp",
        "port": port,
        "backend_port": backend_port,
        "llama_server_pid": backend_proc.pid,
        "decide_pid": decide_proc.pid,
        "gguf": _cfg_str(cfg, "gguf_path"),
        "model": _cfg_str(cfg, "selected_model") or Path(_cfg_str(cfg, "config_dir")).name,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    message = (f"Classifier running at {classifier_endpoint_url(cfg)} "
               f"(llama-server pid {backend_proc.pid}, startlux-decide pid {decide_proc.pid})")
    _notify(log_callback, message)
    return message


def _start_prism(cfg: dict, log_callback) -> str:
    backend = str(cfg.get("backend") or "")
    distro = _cfg_str(cfg, "wsl_distro") or "Ubuntu" if backend == "prism-wsl" else ""
    port = _cfg_int(cfg, "port", 0)
    probe_host = _probe_host(cfg.get("host"))
    shell_cmd = build_prism_shell_command(cfg)

    pid_probe = (
        f"python3 -c 'import os; "
        f"pids=[p for p in os.listdir(\"/proc\") if p.isdigit()]; "
        f"hits=[int(p) for p in pids if os.path.exists(f\"/proc/{{p}}/cmdline\") and "
        f"\"startlux_prism.server\" in open(f\"/proc/{{p}}/cmdline\",\"rb\").read().decode(\"utf-8\",\"ignore\") and "
        f"\"--port\\x00{port}\" in open(f\"/proc/{{p}}/cmdline\",\"rb\").read().decode(\"utf-8\",\"ignore\")]; "
        f"print(max(hits) if hits else \"\")'"
    )

    if backend == "prism-wsl":
        prism_dir = _shell_path(_cfg_str(cfg, "prism_dir") or "~/src/StartLux-Prism")
        prism_venv = _shell_path(_cfg_str(cfg, "prism_venv") or "~/src/StartLux-Prism/.venv")
        log_ref = f"{PRISM_WSL_CACHE_DIR}/{PRISM_LOG_NAME}"
        pid_ref = f"{PRISM_WSL_CACHE_DIR}/{PRISM_PIDFILE_NAME}"
        script = (
            f"mkdir -p {PRISM_WSL_CACHE_DIR} && "
            f"cd {prism_dir} || exit 1; "
            f"[ -f {prism_venv}/bin/activate ] && . {prism_venv}/bin/activate; "
            f"[ -f scripts/cuda_env.sh ] && . scripts/cuda_env.sh; "
            f"setsid nohup {shell_cmd} >> {log_ref} 2>&1 < /dev/null & "
            f"sleep 1; {pid_probe} > {pid_ref}"
        )
        try:
            result = _wsl_bash(distro, script, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"Failed to start Prism in WSL ({distro}): {exc}") from exc
    else:
        cache = _classifier_cache_dir()
        cache.mkdir(parents=True, exist_ok=True)
        log_path = cache / PRISM_LOG_NAME
        pidfile = cache / PRISM_PIDFILE_NAME
        prism_dir = str(Path(_cfg_str(cfg, "prism_dir") or "~/src/StartLux-Prism").expanduser())
        prism_venv = str(Path(_cfg_str(cfg, "prism_venv") or "~/src/StartLux-Prism/.venv").expanduser())
        script = (
            f"cd {shlex.quote(prism_dir)} || exit 1; "
            f"[ -f {shlex.quote(prism_venv)}/bin/activate ] && . {shlex.quote(prism_venv)}/bin/activate; "
            f"[ -f scripts/cuda_env.sh ] && . scripts/cuda_env.sh; "
            f"setsid nohup {shell_cmd} >> {shlex.quote(str(log_path))} 2>&1 < /dev/null & "
            f"sleep 1; {pid_probe} > {shlex.quote(str(pidfile))}"
        )
        try:
            result = subprocess.run(["bash", "-lc", script], capture_output=True, timeout=30,
                                    **({"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if IS_WINDOWS else {}))
        except FileNotFoundError as exc:
            raise RuntimeError("bash is required to start the Prism backend on this system.") from exc
        except subprocess.SubprocessError as exc:
            raise RuntimeError(f"Failed to start Prism: {exc}") from exc

    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip() if result.stderr else ""
        raise RuntimeError(f"Prism classifier failed to start: {stderr or f'exit code {result.returncode}'}")

    pid = _read_prism_pid(cfg)
    deadline = time.monotonic() + 60.0
    while True:
        if pid and not _pid_alive(pid, distro):
            raise RuntimeError(
                f"Prism classifier exited immediately: {_prism_log_tail(cfg, distro)}")
        if _port_is_listening(port, probe_host):
            message = f"Prism classifier running at {classifier_endpoint_url(cfg)}"
            if pid:
                message += f" (pid {pid})"
            _notify(log_callback, message)
            return message
        if time.monotonic() >= deadline:
            message = (f"Prism classifier starting (port {port} not listening yet); "
                       f"check the log at {PRISM_WSL_CACHE_DIR}/{PRISM_LOG_NAME}")
            _notify(log_callback, message)
            return message
        time.sleep(0.5)


def _prism_log_tail(cfg: dict, distro: str = "") -> str:
    if distro:
        try:
            result = _wsl_bash(distro, f"tail -n 20 {PRISM_WSL_CACHE_DIR}/{PRISM_LOG_NAME} 2>/dev/null",
                               timeout=5)
            return result.stdout.decode("utf-8", errors="replace").strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return _log_tail(_classifier_cache_dir() / PRISM_LOG_NAME)


def _remove_prism_pidfile(cfg: dict) -> None:
    backend = str(cfg.get("backend") or "")
    if backend == "prism-wsl":
        distro = _cfg_str(cfg, "wsl_distro") or "Ubuntu"
        try:
            _wsl_bash(distro, f"rm -f {PRISM_WSL_CACHE_DIR}/{PRISM_PIDFILE_NAME}", timeout=5)
        except (OSError, subprocess.SubprocessError):
            pass
        return
    try:
        (_classifier_cache_dir() / PRISM_PIDFILE_NAME).unlink()
    except OSError:
        pass


def classifier_stop(cfg: dict, log_callback=None) -> str:
    """Stop the classifier — only processes we can verify we started."""
    backend = str(cfg.get("backend") or "")
    if backend == "llamacpp":
        message = _stop_llamacpp()
    elif backend in ("prism", "prism-wsl"):
        message = _stop_prism(cfg)
    else:
        raise RuntimeError(f"Unknown classifier backend {backend!r}.")
    _notify(log_callback, message)
    return message


def _stop_llamacpp() -> str:
    state = _read_state()
    if not state:
        return "Classifier is not running (no tracked processes)."
    model = str(state.get("model") or "").strip().lower()
    gguf_name = Path(str(state.get("gguf") or "")).name.lower() or "llama-server"
    stopped: list[int] = []
    skipped: list[int] = []
    # Stop the decide front-end first, then the llama-server backend.
    targets = (
        (state.get("decide_pid"), ("startlux", model) if model else ("startlux",)),
        (state.get("llama_server_pid"), (gguf_name, "llama-server")),
    )
    for pid, expected in targets:
        if not isinstance(pid, int) or pid <= 0:
            continue
        if not _pid_alive(pid):
            stopped.append(pid)  # already gone
            continue
        cmdline = _process_cmdline(pid).lower()
        if not cmdline:
            skipped.append(pid)  # identity unknown — never kill blind
            continue
        if not any(token and token in cmdline for token in expected):
            skipped.append(pid)
            continue
        _terminate_pid(pid)
        stopped.append(pid)
    _clear_state()
    parts = []
    if stopped:
        parts.append("stopped pid(s) " + ", ".join(str(p) for p in stopped))
    if skipped:
        parts.append("skipped pid(s) " + ", ".join(str(p) for p in skipped)
                     + " (process identity did not match)")
    return "Classifier " + ("; ".join(parts) if parts else "not running")


def _stop_prism(cfg: dict) -> str:
    backend = str(cfg.get("backend") or "")
    distro = _cfg_str(cfg, "wsl_distro") or "Ubuntu" if backend == "prism-wsl" else ""
    pid = _read_prism_pid(cfg)
    if not pid:
        _remove_prism_pidfile(cfg)
        return "Classifier is not running (no tracked Prism process)."
    if not _pid_alive(pid, distro):
        _remove_prism_pidfile(cfg)
        return "Prism classifier was not running; stale pid file removed."
    cmdline = _process_cmdline(pid, distro).lower()
    if "startlux_prism.server" not in cmdline:
        return f"Refused to stop pid {pid}: process identity did not match Prism."
    if distro:
        try:
            _wsl_bash(distro, f"kill {pid}", timeout=5)
        except (OSError, subprocess.SubprocessError):
            pass
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and _pid_alive(pid, distro):
            time.sleep(0.2)
        if _pid_alive(pid, distro):
            try:
                _wsl_bash(distro, f"kill -9 {pid}", timeout=5)
            except (OSError, subprocess.SubprocessError):
                pass
    else:
        _terminate_pid(pid)
    _remove_prism_pidfile(cfg)
    port = _cfg_int(cfg, "port", 0)
    if port:
        probe_host = _probe_host(cfg.get("host"))
        close_deadline = time.monotonic() + 3.0
        while time.monotonic() < close_deadline and _port_is_listening(port, probe_host):
            time.sleep(0.15)
    return f"Prism classifier stopped (pid {pid})."


def classifier_restart(cfg: dict, llama_server_path: str = "", log_callback=None) -> str:
    """Stop (best effort) then start the classifier."""
    try:
        classifier_stop(cfg, log_callback)
    except RuntimeError:
        pass  # nothing running / stale state — proceed to start
    time.sleep(1.0)
    return classifier_start(cfg, llama_server_path, log_callback)


def classifier_test_probe(cfg: dict, timeout: float = 15.0) -> dict:
    """Send a real lightweight /v1/systemone request (billing-vs-technical
    choice + urgent predicate) and measure wall latency. Raises RuntimeError
    with clear details on failure."""
    url = classifier_endpoint_url(cfg)
    request = urllib.request.Request(
        url,
        data=json.dumps(PROBE_BODY).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Classifier probe failed with HTTP {exc.code}: {url}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Classifier probe failed: {exc.reason}") from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Classifier probe failed: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Classifier probe returned an unexpected response.")
    latency_ms = int((time.monotonic() - started) * 1000)
    return {
        "ok": True,
        "latency_ms": latency_ms,
        "model": str(payload.get("model") or ""),
        "answers": payload.get("answers") or {},
    }


# ---------------------------------------------------------------------------
# OpenChamber sync
# ---------------------------------------------------------------------------

def default_openchamber_dir() -> Path:
    env_value = str(os.environ.get("OPENCHAMBER_DATA_DIR") or "").strip()
    if env_value:
        return Path(env_value)
    return Path.home() / ".config" / "openchamber"


def sync_openchamber_classifier(url: str, model: str, openchamber_dir=None) -> list[Path]:
    """Atomically publish the classifier endpoint for OpenChamber's custom
    classification provider. Returns the written paths."""
    target = Path(openchamber_dir) if openchamber_dir else default_openchamber_dir()
    target.mkdir(parents=True, exist_ok=True)
    endpoint_path = target / "classifier-endpoint.json"
    classification_path = target / "classification.json"
    _write_atomic_json(endpoint_path, {
        "version": 1,
        "endpoint": {"url": str(url), "model": str(model)},
    })
    _write_atomic_json(classification_path, {"version": 1, "source": "custom"})
    return [endpoint_path, classification_path]