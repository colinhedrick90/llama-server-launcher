from __future__ import annotations

import glob
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

# Classifier (StartLux-Decision / StartLux-Prism) settings live in classifier_core.
from classifier_core import default_classifier_settings


DEFAULT_PROFILE = {
    "mode": "single",
    "model": "",
    "models_dir": "",
    "models_preset": "",
    "models_max": 4,
    "models_autoload": True,
    # Router only: MiB of device memory to keep free; the router unloads the
    # least recently used models until a new one fits. Blank = disabled.
    "models_memory_margin": "",
    "device": "Vulkan0",
    "gpu_layers": "all",
    "fit": "on",
    "context_size": 65536,
    "parallel": 1,
    "flash_attn": "auto",
    "jinja": True,
    "threads": "",
    "cache_type_k": "",
    "cache_type_v": "",
    # Newer llama.cpp (late Dec 2026): activation dtype (blank = default f32),
    # host RAM tier for MoE cache in MiB (blank/0 = off), and chat tool-choice
    # prompt hints (blank = server default). Omitted when blank/0 for older builds.
    "act_type": "",
    "moe_cache_host_mib": "",
    "prompt_hints": "",
    "batch_size": "",
    "ubatch_size": "",
    "n_cpu_moe": "",
    "cpu_moe": False,
    "mlock": False,
    "no_mmap": False,
    "sleep_idle_seconds": "",
    "alias": "",
    "host": "127.0.0.1",
    "port": 8085,
    "extra_args": "",
}

# Valid KV cache quantization types accepted by --cache-type-k / --cache-type-v.
CACHE_TYPES = ("f32", "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl")
# Valid activation data types accepted by --act-type (llama.cpp late Dec 2026+).
ACT_TYPES = ("f32", "bf16")
# Valid values accepted by --prompt-hints (llama.cpp late Dec 2026+).
PROMPT_HINTS_VALUES = ("on", "off")


@dataclass(frozen=True)
class ModelInfo:
    name: str
    path: str
    size_gib: float

    @property
    def label(self) -> str:
        return f"{self.name} ({self.size_gib:.2f} GiB)"


IS_WINDOWS = os.name == "nt"


def default_model_root() -> Path:
    """Where GGUFs live by default. C:\\localai on Windows, ~/models on Linux."""
    if IS_WINDOWS:
        return Path(r"C:\localai")
    return Path.home() / "models"


def default_settings_path() -> Path:
    if IS_WINDOWS:
        base = Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "LlamaServerLauncher" / "settings.json"


def huggingface_cache_path() -> Path:
    return Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def default_hf_cache_dir() -> str:
    root = default_model_root()
    if root.exists():
        return str(root)
    hf_home = os.getenv("HF_HOME")
    if hf_home:
        return hf_home
    return str(Path.home() / ".cache" / "huggingface" / "hub")


def find_llama_server() -> str:
    found = shutil.which("llama-server")
    return str(Path(found).resolve()) if found else ""


def discover_models(roots: Iterable[Path | str]) -> list[ModelInfo]:
    found: dict[str, ModelInfo] = {}
    for raw_root in roots:
        root = Path(raw_root).expanduser()
        if not root.is_dir():
            continue
        for path in root.rglob("*.gguf"):
            if not path.is_file() or path.name.casefold().startswith("mmproj"):
                continue
            resolved = str(path.resolve())
            found[resolved.casefold()] = ModelInfo(
                name=path.name,
                path=resolved,
                size_gib=path.stat().st_size / (1024**3),
            )
    return sorted(found.values(), key=lambda item: (item.name.casefold(), item.path.casefold()))


_DEVICE_RE = re.compile(r"^(?P<name>[A-Za-z][A-Za-z0-9_]*\d+)\s*:")


def parse_devices(output: str) -> list[str]:
    """Pull backend device ids (Vulkan0, CUDA1, ROCm0, ...) out of --list-devices.

    Must not match on "contains a colon" alone: RADV prints warnings such as
    'WARNING: radv is not a conformant Vulkan implementation' and
    'WARNING: [Loader Message] Code 0 : ICD for selected physical device...'
    which would otherwise show up as phantom devices named WARNING.
    """
    devices = []
    for line in output.splitlines():
        match = _DEVICE_RE.match(line.strip())
        if match:
            name = match.group("name")
            if name not in devices:
                devices.append(name)
    return devices


def list_devices(server_path: str) -> list[str]:
    if not server_path or not Path(server_path).is_file():
        return []
    result = subprocess.run(
        [server_path, "--list-devices"],
        capture_output=True,
        text=True,
        timeout=15,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return parse_devices(result.stdout + "\n" + result.stderr)


def _strip_matching_quotes(arg: str) -> str:
    return arg[1:-1] if len(arg) >= 2 and arg[0] == arg[-1] == '"' else arg


def parse_extra_args(extra: str) -> list[str]:
    args: list[str] = []
    for line in str(extra).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        args.extend(_strip_matching_quotes(arg) for arg in shlex.split(stripped, posix=False))
    return args


DEFAULT_DOWNLOAD_ROOT = str(default_model_root())
_HF_API_BASE = "https://huggingface.co"
# Auxiliary GGUFs that belong with a model regardless of quant choice:
# multimodal projectors (mmproj-*.gguf) and MTP/draft weights (*mtp*.gguf).
_AUX_FILE_TOKENS = ("mmproj", "mtp")


@dataclass(frozen=True)
class RepoFile:
    path: str
    size_gib: float

    @property
    def label(self) -> str:
        return f"{self.path} ({self.size_gib:.2f} GiB)"


def normalize_repo_id(text: str) -> str:
    repo = str(text).strip().strip("/")
    for prefix in ("https://huggingface.co/", "http://huggingface.co/", "huggingface.co/"):
        if repo.casefold().startswith(prefix.casefold()):
            repo = repo[len(prefix):]
            break
    parts = [part for part in repo.split("/") if part]
    # Trim URL suffixes such as /tree/main or /blob/main/file.gguf.
    if len(parts) > 2 and parts[2] in ("tree", "blob", "resolve"):
        parts = parts[:2]
    return "/".join(parts[:2])


def model_download_dir(repo_id: str, root: str = DEFAULT_DOWNLOAD_ROOT) -> str:
    name = normalize_repo_id(repo_id).rsplit("/", 1)[-1]
    return str(Path(root) / name)


def _hf_token() -> str:
    token = os.getenv("HF_TOKEN", "").strip()
    if token:
        return token
    token_path = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
    try:
        return token_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def parse_repo_gguf_files(payload: list) -> list[RepoFile]:
    files = []
    for item in payload:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        path = str(item.get("path", ""))
        if not path.casefold().endswith(".gguf"):
            continue
        files.append(RepoFile(path=path, size_gib=float(item.get("size", 0) or 0) / (1024**3)))
    return sorted(files, key=lambda item: item.path.casefold())


def list_repo_gguf_files(repo_id: str, timeout: float = 30.0) -> list[RepoFile]:
    repo = normalize_repo_id(repo_id)
    if "/" not in repo:
        raise ValueError("Enter a repo id such as owner/model-GGUF.")
    url = f"{_HF_API_BASE}/api/models/{repo}/tree/main?recursive=true"
    headers = {"User-Agent": "LlamaServerLauncher"}
    token = _hf_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    payload: list = []
    while url:
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload.extend(json.loads(response.read().decode("utf-8")))
            link = response.headers.get("Link", "")
        url = ""
        for part in link.split(","):
            if 'rel="next"' in part and "<" in part:
                url = part[part.index("<") + 1 : part.index(">")]
    return parse_repo_gguf_files(payload)


def select_model_files(paths: Iterable[str], pattern: str) -> list[str]:
    pattern_cf = str(pattern).strip().casefold()
    selected = []
    for path in paths:
        name = str(path).rsplit("/", 1)[-1].casefold()
        is_aux = any(token in name for token in _AUX_FILE_TOKENS)
        if is_aux or (pattern_cf and pattern_cf in str(path).casefold()):
            selected.append(str(path))
    return selected


def build_hf_download_command(
    repo_id: str, files: Iterable[str], local_dir: str, hf_path: str = "hf"
) -> list[str]:
    return [
        hf_path,
        "download",
        normalize_repo_id(repo_id),
        *files,
        "--local-dir",
        str(local_dir),
    ]


def run_hf_download(
    repo_id: str,
    files: list[str],
    local_dir: str,
    on_line: Callable[[str], None],
    hf_path: str = "hf",
) -> int:
    if not files:
        raise ValueError("Select at least one file to download.")
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    command = build_hf_download_command(repo_id, files, local_dir, hf_path)
    run_command = command
    if os.name == "nt":
        script = "& " + " ".join(_quote_powershell_arg(arg) for arg in command)
        run_command = ["powershell", "-NoProfile", "-Command", script]
    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "PYTHONEXECUTABLE", "__PYVENV_LAUNCHER__"):
        env.pop(name, None)
    process = subprocess.Popen(
        run_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert process.stdout is not None
    for line in process.stdout:
        stripped = line.rstrip()
        if stripped:
            on_line(stripped)
    return process.wait()


def parse_hf_cache_model_ids(output: str) -> list[str]:
    ids = []
    for line in output.splitlines():
        item = line.strip()
        if item.startswith("model/"):
            ids.append(item)
    return list(dict.fromkeys(ids))


def build_hf_cache_list_command(cache_dir: str, hf_path: str = "hf") -> list[str]:
    return [hf_path, "cache", "ls", "--cache-dir", str(cache_dir), "--format", "quiet"]


def build_hf_cache_remove_command(
    cache_dir: str, repo_id: str, *, dry_run: bool, hf_path: str = "hf"
) -> list[str]:
    return [
        hf_path,
        "cache",
        "rm",
        str(repo_id),
        "--cache-dir",
        str(cache_dir),
        "--dry-run" if dry_run else "--yes",
    ]


def _quote_powershell_arg(arg: str) -> str:
    return "'" + str(arg).replace("'", "''") + "'"


def _run_cli_command(command: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    run_command = command
    if os.name == "nt":
        script = "& " + " ".join(_quote_powershell_arg(arg) for arg in command)
        run_command = ["powershell", "-NoProfile", "-Command", script]
    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "PYTHONEXECUTABLE", "__PYVENV_LAUNCHER__"):
        env.pop(name, None)
    return subprocess.run(
        run_command,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def list_hf_cache_models(cache_dir: str, hf_path: str = "hf") -> list[str]:
    result = _run_cli_command(build_hf_cache_list_command(cache_dir, hf_path), timeout=30)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout or "hf cache ls failed").strip())
    return parse_hf_cache_model_ids(result.stdout)


def run_hf_cache_remove(
    cache_dir: str, repo_id: str, *, dry_run: bool, hf_path: str = "hf"
) -> str:
    result = _run_cli_command(
        build_hf_cache_remove_command(cache_dir, repo_id, dry_run=dry_run, hf_path=hf_path),
        timeout=120,
    )
    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode != 0:
        raise RuntimeError(output or "hf cache rm failed")
    return output


def validate_profile(profile: dict) -> list[str]:
    errors = []
    if profile.get("mode", "single") == "router":
        models_dir = str(profile.get("models_dir", "")).strip()
        if not models_dir:
            errors.append("Select a models directory.")
        elif not Path(models_dir).is_dir():
            errors.append("The selected models directory does not exist.")
        models_preset = str(profile.get("models_preset", "")).strip()
        if models_preset and not Path(models_preset).is_file():
            errors.append("The selected models preset does not exist.")
        try:
            if int(profile.get("models_max", -1)) < 0:
                raise ValueError
        except (TypeError, ValueError):
            errors.append("Maximum loaded models must be zero or a positive integer.")
        margin = str(profile.get("models_memory_margin", "")).strip()
        if margin:
            try:
                if int(margin) < 0:
                    raise ValueError
            except (TypeError, ValueError):
                errors.append("Memory margin must be blank or a whole number of MiB (0 or more).")
    else:
        if not str(profile.get("model", "")).strip():
            errors.append("Select a GGUF model.")
        elif not Path(str(profile["model"])).is_file():
            errors.append("The selected GGUF model does not exist.")
    try:
        port = int(profile.get("port", 0))
        if not 1 <= port <= 65535:
            raise ValueError
    except (TypeError, ValueError):
        errors.append("Port must be between 1 and 65535.")
    for key, label, minimum in (
        ("context_size", "Context size", 1),
        ("parallel", "Parallel slots", 1),
    ):
        try:
            if int(profile.get(key, 0)) < minimum:
                raise ValueError
        except (TypeError, ValueError):
            errors.append(f"{label} must be a positive integer.")
    if str(profile.get("flash_attn", "auto")).strip().lower() not in {"auto", "on", "off"}:
        errors.append("Flash attention must be auto, on, or off.")
    threads = str(profile.get("threads", "")).strip()
    if threads:
        try:
            int(threads)
        except (TypeError, ValueError):
            errors.append("Threads must be blank or an integer.")
    for key, label in (("batch_size", "Batch size"), ("ubatch_size", "Micro-batch size")):
        value = str(profile.get(key, "")).strip()
        if value:
            try:
                if int(value) < 1:
                    raise ValueError
            except (TypeError, ValueError):
                errors.append(f"{label} must be blank or a positive integer.")
    n_cpu_moe = str(profile.get("n_cpu_moe", "")).strip()
    if n_cpu_moe:
        try:
            if int(n_cpu_moe) < 0:
                raise ValueError
        except (TypeError, ValueError):
            errors.append("CPU MoE layers must be blank or zero or a positive integer.")
    for key, label in (("cache_type_k", "KV cache type (K)"), ("cache_type_v", "KV cache type (V)")):
        value = str(profile.get(key, "")).strip()
        if value and value not in CACHE_TYPES:
            errors.append(f"{label} must be blank or one of: {', '.join(CACHE_TYPES)}.")
    act_type = str(profile.get("act_type", "")).strip().lower()
    if act_type and act_type not in ACT_TYPES:
        errors.append(f"Activation type must be blank or one of: {', '.join(ACT_TYPES)}.")
    moe_cache_host = str(profile.get("moe_cache_host_mib", "")).strip()
    if moe_cache_host:
        try:
            if int(moe_cache_host) < 0:
                raise ValueError
        except (TypeError, ValueError):
            errors.append("MoE host cache must be blank or a whole number of MiB (0 or more).")
    prompt_hints = str(profile.get("prompt_hints", "")).strip().lower()
    if prompt_hints and prompt_hints not in PROMPT_HINTS_VALUES:
        errors.append(f"Prompt hints must be blank or one of: {', '.join(PROMPT_HINTS_VALUES)}.")
    sleep_idle_seconds = str(profile.get("sleep_idle_seconds", "")).strip()
    if sleep_idle_seconds:
        try:
            if int(sleep_idle_seconds) < -1:
                raise ValueError
        except (TypeError, ValueError):
            errors.append("Sleep idle seconds must be blank or an integer greater than or equal to -1.")
    return errors


def load_mode_for(mlock: bool, no_mmap: bool) -> str:
    """Map the mlock / No mmap checkboxes to --load-mode ("" = server default).

    llama.cpp removed --mlock and --no-mmap in Dec 2026; --load-mode has been
    accepted since well before that, so it works on old and new builds.
    """
    if mlock and no_mmap:
        return "mlock"
    if mlock:
        return "mmap+mlock"
    if no_mmap:
        return "none"
    return ""


def build_server_command(server_path: str, profile: dict) -> list[str]:
    command = [server_path]
    if profile.get("mode", "single") == "router":
        command.extend(["--models-dir", str(profile["models_dir"])])
        models_preset = str(profile.get("models_preset", "")).strip()
        if models_preset:
            command.extend(["--models-preset", models_preset])
        command.extend(["--models-max", str(profile["models_max"])])
        command.append(
            "--models-autoload" if profile.get("models_autoload", True) else "--no-models-autoload"
        )
        # Newer llama.cpp only (Dec 2026). 0 means disabled, so blank and 0 are
        # both omitted and older builds without the flag keep starting.
        margin = str(profile.get("models_memory_margin", "")).strip()
        if margin and margin != "0":
            command.extend(["--models-memory-margin", margin])
    else:
        command.extend(
            [
                "--model",
                str(profile["model"]),
                "--device",
                str(profile["device"]),
                "--gpu-layers",
                str(profile["gpu_layers"]),
                "--fit",
                str(profile["fit"]),
                "--ctx-size",
                str(profile["context_size"]),
                "--parallel",
                str(profile["parallel"]),
            ]
        )
    # Only send these when they differ from llama-server's own defaults
    # (flash-attn auto, jinja on). In router mode a launcher-level flag
    # overrides every preset section, so sending the default would silently
    # replace e.g. a preset's "flash-attn = on".
    flash_attn = str(profile.get("flash_attn", "auto")).strip().lower()
    if flash_attn != "auto":
        command.extend(["--flash-attn", flash_attn])
    if not profile.get("jinja", True):
        command.append("--no-jinja")
    threads = str(profile.get("threads", "")).strip()
    if threads:
        command.extend(["--threads", threads])
    for flag, key in (("--cache-type-k", "cache_type_k"), ("--cache-type-v", "cache_type_v")):
        value = str(profile.get(key, "")).strip()
        if value:
            command.extend([flag, value])
    # Newer llama.cpp only (late Dec 2026). Blank / 0 are omitted so older
    # builds without these flags keep starting and router presets are preserved.
    act_type = str(profile.get("act_type", "")).strip().lower()
    if act_type:
        command.extend(["--act-type", act_type])
    moe_cache_host = str(profile.get("moe_cache_host_mib", "")).strip()
    if moe_cache_host and moe_cache_host != "0":
        command.extend(["--moe-cache-host-mib", moe_cache_host])
    prompt_hints = str(profile.get("prompt_hints", "")).strip().lower()
    if prompt_hints:
        command.extend(["--prompt-hints", prompt_hints])
    for flag, key in (("--batch-size", "batch_size"), ("--ubatch-size", "ubatch_size")):
        value = str(profile.get(key, "")).strip()
        if value:
            command.extend([flag, value])
    if profile.get("cpu_moe"):
        command.append("--cpu-moe")
    else:
        n_cpu_moe = str(profile.get("n_cpu_moe", "")).strip()
        if n_cpu_moe:
            command.extend(["--n-cpu-moe", n_cpu_moe])
    load_mode = load_mode_for(bool(profile.get("mlock")), bool(profile.get("no_mmap")))
    if load_mode:
        command.extend(["--load-mode", load_mode])
    sleep_idle_seconds = str(profile.get("sleep_idle_seconds", "")).strip()
    if sleep_idle_seconds:
        command.extend(["--sleep-idle-seconds", sleep_idle_seconds])
    alias = str(profile.get("alias", "")).strip()
    if alias:
        command.extend(["--alias", alias])
    command.extend(
        [
            "--host",
            str(profile["host"]),
            "--port",
            str(profile["port"]),
        ]
    )
    extra = str(profile.get("extra_args", "")).strip()
    if extra:
        command.extend(parse_extra_args(extra))
    return command


def is_port_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, int(port)))
            return True
        except OSError:
            return False


# Router model statuses (lowercase, per /v1/models) that still hold VRAM.
ROUTER_LOADED_STATUSES = {"loaded", "loading", "sleeping"}
# Unload endpoint moved under /v1 on newer builds; try the legacy path first.
_ROUTER_UNLOAD_PATHS = ("/models/unload", "/v1/models/unload")


# Wildcard BIND addresses are not valid CONNECT destinations. The profile's
# `host` is what llama-server binds to; when it is a wildcard the client half
# has to dial loopback instead, or every router query fails.
_WILDCARD_HOSTS = {"0.0.0.0", "::", "[::]", "*"}


def _client_host(host: str) -> str:
    h = (host or "").strip()
    return "127.0.0.1" if h in _WILDCARD_HOSTS or not h else h


def _router_api_key() -> str:
    """
    Router auth key. Without this header the router answers 401 to every query
    once `--api-key` is set, which silently breaks the Loaded Models panel *and*
    model unloading.

    Resolved from the selected profile's extra_args rather than the environment:
    a GUI app launched from Explorer inherits Explorer's environment, which is
    captured at logon and does NOT see a later-added user variable. LLAMA_API_KEY
    is still honoured as an explicit override when present.
    """
    env_key = (os.environ.get("LLAMA_API_KEY") or "").strip()
    if env_key:
        return env_key
    try:
        raw = json.loads(default_settings_path().read_text(encoding="utf-8"))
        profile = raw.get("profiles", {}).get(raw.get("selected_profile", ""), {})
        args = parse_extra_args(profile.get("extra_args", ""))
        for index, arg in enumerate(args):
            if arg == "--api-key" and index + 1 < len(args):
                return args[index + 1].strip()
            if arg.startswith("--api-key="):
                return arg.split("=", 1)[1].strip()
    except Exception:
        pass  # unreadable settings -> behave as if no key is configured
    return ""


def _router_request(host: str, port, path: str, *, data: bytes | None = None, timeout: float = 10.0):
    url = f"http://{_client_host(host)}:{port}{path}"
    headers = {"Content-Type": "application/json"} if data is not None else {}
    key = _router_api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    method = "POST" if data is not None else "GET"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
    return json.loads(body) if body.strip() else {}


def parse_router_models(payload: dict) -> list[dict]:
    models = []
    for item in payload.get("data", []):
        status = item.get("status")
        value = status.get("value") if isinstance(status, dict) else status
        models.append({"id": str(item.get("id", "")), "status": str(value or "").lower()})
    return models


def list_router_models(host: str, port, timeout: float = 10.0) -> list[dict]:
    return parse_router_models(_router_request(host, port, "/v1/models", timeout=timeout))


def router_loaded_models(host: str, port, timeout: float = 10.0) -> list[str]:
    return [
        model["id"]
        for model in list_router_models(host, port, timeout=timeout)
        if model["status"] in ROUTER_LOADED_STATUSES
    ]


def unload_router_model(host: str, port, model_id: str, timeout: float = 30.0) -> None:
    data = json.dumps({"model": model_id}).encode("utf-8")
    last_error: urllib.error.HTTPError | None = None
    for path in _ROUTER_UNLOAD_PATHS:
        try:
            _router_request(host, port, path, data=data, timeout=timeout)
            return
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code == 404:
                continue
            raise
    if last_error is not None:
        raise last_error


def _dedicated_gpu_memory_gib_windows(pid: int) -> float | None:
    script = (
        "$c=Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue;"
        f"$s=$c.CounterSamples|Where-Object{{$_.InstanceName -match 'pid_{pid}_'}}|"
        "Measure-Object CookedValue -Sum;"
        "if($s.Sum){[math]::Round($s.Sum/1GB,2)}else{0}"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return float(result.stdout.strip() or 0)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _dedicated_gpu_memory_gib_linux(pid: int) -> float | None:
    """Sum VRAM for a pid from amdgpu's DRM fdinfo.

    The kernel exposes per-client VRAM under /proc/<pid>/fdinfo/<fd> as
    'drm-memory-vram: <n> KiB'. A process holds several fds against the same
    DRM client, so dedupe on drm-client-id or the total comes out multiplied.
    Works for any DRM driver that reports the standard keys, not just amdgpu.
    """
    fdinfo_dir = Path("/proc") / str(pid) / "fdinfo"
    if not fdinfo_dir.is_dir():
        return None
    per_client: dict[str, int] = {}
    try:
        for entry in fdinfo_dir.iterdir():
            try:
                text = entry.read_text(errors="replace")
            except OSError:
                continue
            if "drm-memory-vram" not in text:
                continue
            client_id = ""
            vram_kib = 0
            for line in text.splitlines():
                key, _, value = line.partition(":")
                key = key.strip()
                value = value.strip()
                if key == "drm-client-id":
                    client_id = value
                elif key == "drm-memory-vram":
                    number = value.split()[0] if value.split() else "0"
                    try:
                        vram_kib = int(number)
                    except ValueError:
                        vram_kib = 0
            key_name = client_id or entry.name
            per_client[key_name] = max(per_client.get(key_name, 0), vram_kib)
    except OSError:
        return None
    if not per_client:
        return 0.0
    return round(sum(per_client.values()) / (1024 * 1024), 2)


def dedicated_gpu_memory_gib(pid: int) -> float | None:
    if IS_WINDOWS:
        return _dedicated_gpu_memory_gib_windows(pid)
    return _dedicated_gpu_memory_gib_linux(pid)


class SettingsStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else default_settings_path()

    @staticmethod
    def defaults() -> dict:
        return {
            "llama_server": find_llama_server(),
            "custom_model_folder": "",
            "hf_cache_dir": default_hf_cache_dir(),
            "fim_proxy_config": FIM_PROXY_CONFIG,
            "fim_proxy_executable": "",
            "fim_proxy_workspace": "",
            "selected_profile": "Default",
            "profiles": {"Default": dict(DEFAULT_PROFILE)},
            "classifier": default_classifier_settings(),
        }

    def load(self) -> dict:
        settings = self.defaults()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            settings.update({key: raw[key] for key in settings if key in raw})
            # Merge classifier defaults under any stored classifier settings so
            # keys added in newer versions survive upgrades of old settings files.
            raw_classifier = raw.get("classifier")
            if isinstance(raw_classifier, dict):
                settings["classifier"] = {**default_classifier_settings(), **raw_classifier}
            profiles = raw.get("profiles", {})
            settings["profiles"] = {
                name: {**DEFAULT_PROFILE, **profile}
                for name, profile in profiles.items()
                if isinstance(name, str) and isinstance(profile, dict)
            }
            settings["profiles"].setdefault("Default", dict(DEFAULT_PROFILE))
            if settings["selected_profile"] not in settings["profiles"]:
                settings["selected_profile"] = "Default"
        except (OSError, ValueError, TypeError):
            pass
        return settings

    def save(self, settings: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        temp.replace(self.path)


class ManagedServer:
    def __init__(self, log_callback: Callable[[str], None]):
        self.log_callback = log_callback
        self.process: subprocess.Popen[str] | None = None
        self._reader: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    @property
    def pid(self) -> int | None:
        return self.process.pid if self.running and self.process else None

    def start(self, command: list[str], cwd: str | None = None) -> None:
        if self.running:
            raise RuntimeError("The managed server is already running.")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        self.process = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=flags,
        )
        self._reader = threading.Thread(target=self._read_output, daemon=True)
        self._reader.start()

    def _read_output(self) -> None:
        process = self.process
        if not process or not process.stdout:
            return
        for line in process.stdout:
            self.log_callback(line.rstrip())
        code = process.wait()
        self.log_callback(f"[launcher] llama-server exited with code {code}.")

    def stop(self, timeout: float = 5.0) -> None:
        process = self.process
        if not process or process.poll() is not None:
            return
        self.log_callback("[launcher] Stopping llama-server...")
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.log_callback("[launcher] Server did not stop in time; forcing shutdown.")
            process.kill()
            process.wait(timeout=timeout)
        deadline = time.monotonic() + 1
        while process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if self._reader and self._reader is not threading.current_thread():
            self._reader.join(timeout=1)
        if process.stdout:
            process.stdout.close()


# --- FIM context proxy -------------------------------------------------------
#
# The launcher starts the proxy itself, as a detached process: it is not a child
# of an editor terminal, so editor reloads do not take it down, and it keeps
# running if the launcher is closed. Nothing is registered with the OS (no
# scheduled task, no systemd unit); the same code path works on Windows and
# Linux. A start is refused while the proxy port is already held, so two copies
# never fight for it.

FIM_PROXY_DEFAULT_HOST = "127.0.0.1"
FIM_PROXY_DEFAULT_PORT = 8012
FIM_PROXY_HEALTH_URL = f"http://{FIM_PROXY_DEFAULT_HOST}:{FIM_PROXY_DEFAULT_PORT}/health"
# Default location only. The config can live anywhere; the UI lets the user
# browse to it and the choice is stored in settings.json ("fim_proxy_config").
FIM_PROXY_CONFIG = str(Path.home() / "llama-fim-context-proxy" / "config.toml")
FIM_PROXY_EXECUTABLE_NAME = "fim-context-proxy"
# Substrings that identify the proxy in a process command line, whichever way
# it was started (console script or `python -m fim_context_proxy`).
_FIM_PROXY_MARKERS = ("fim-context-proxy", "fim_context_proxy")

# Popen handle of a proxy started by this process, kept so it can be reaped.
_fim_proxy_process: subprocess.Popen | None = None


def _run_powershell(script: str, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    """Run a PowerShell snippet.

    Separate from _run_cli_command because that helper single-quotes every
    argument, which turns cmdlet parameter names into positional strings.
    """
    return subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_child_env(),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _child_env() -> dict:
    """Environment for child processes, without this app's own Python settings.

    A PyInstaller build points PYTHONHOME (and, on Linux, LD_LIBRARY_PATH) at
    its unpacked bundle; a child Python would otherwise pick those up.
    """
    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "PYTHONEXECUTABLE", "__PYVENV_LAUNCHER__"):
        env.pop(name, None)
    if "LD_LIBRARY_PATH_ORIG" in env:
        env["LD_LIBRARY_PATH"] = env.pop("LD_LIBRARY_PATH_ORIG")
    return env


def fim_proxy_endpoint(config_path: str | None = None) -> tuple[str, int]:
    """(host, port) the proxy listens on, from [server] in its config.toml."""
    host, port = FIM_PROXY_DEFAULT_HOST, FIM_PROXY_DEFAULT_PORT
    try:
        import tomllib

        with open(fim_proxy_config_path(config_path), "rb") as handle:
            server = tomllib.load(handle).get("server", {})
        host = str(server.get("host") or host)
        port = int(server.get("port") or port)
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return _client_host(host), port


def fim_proxy_base_url(config_path: str | None = None) -> str:
    host, port = fim_proxy_endpoint(config_path)
    return f"http://{host}:{port}"


def fim_proxy_log_path() -> Path:
    """Where a launcher-started proxy writes its output."""
    return default_settings_path().parent / "fim-proxy.log"


def find_fim_proxy_executable(config_path: str | None = None) -> str:
    """Best guess at the proxy executable; "" when it cannot be found.

    Looks in the virtual environment beside the config file first (the usual
    `uv sync` / `pip install -e .` layout), then on PATH.
    """
    project = Path(fim_proxy_config_path(config_path)).parent
    name = FIM_PROXY_EXECUTABLE_NAME + (".exe" if IS_WINDOWS else "")
    bin_dir = "Scripts" if IS_WINDOWS else "bin"
    for venv in (".venv", "venv"):
        candidate = project / venv / bin_dir / name
        if candidate.is_file():
            return str(candidate)
    found = shutil.which(FIM_PROXY_EXECUTABLE_NAME)
    return str(Path(found).resolve()) if found else ""


def build_fim_proxy_command(executable: str, config_path: str, workspace: str = "") -> list[str]:
    command = [str(executable), "--config", str(config_path)]
    if (workspace or "").strip():
        command += ["--workspace", str(Path(workspace.strip()).expanduser())]
    return command


def _looks_like_fim_proxy(command_line: str) -> bool:
    lowered = (command_line or "").casefold()
    return any(marker in lowered for marker in _FIM_PROXY_MARKERS)


def _listening_process(port: int) -> tuple[int, str] | None:
    """(pid, command line) of whatever is listening on a local TCP port."""
    port = int(port)
    if IS_WINDOWS:
        result = _run_powershell(
            f"$c = Get-NetTCPConnection -State Listen -LocalPort {port} -ErrorAction SilentlyContinue "
            "| Select-Object -First 1; "
            "if ($c) { $p = [int]$c.OwningProcess; "
            "$w = Get-CimInstance Win32_Process -Filter \"ProcessId=$p\" -ErrorAction SilentlyContinue; "
            "\"$p|$($w.CommandLine)\" }",
            timeout=30,
        )
        for line in (result.stdout or "").splitlines():
            pid_text, _, command_line = line.strip().partition("|")
            if pid_text.isdigit():
                return int(pid_text), command_line
        return None
    try:
        result = subprocess.run(
            ["ss", "-H", "-ltnp", f"sport = :{port}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"pid=(\d+)", result.stdout or "")
    if not match:
        return None
    pid = int(match.group(1))
    try:
        raw = (Path("/proc") / str(pid) / "cmdline").read_bytes()
        command_line = raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()
    except OSError:
        command_line = ""
    return pid, command_line


def _port_is_listening(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def fim_proxy_health(config_path: str | None = None, timeout: float = 2.0) -> dict:
    """Probe /health. Returns {} when the proxy is not answering."""
    try:
        url = fim_proxy_base_url(config_path) + "/health"
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))
        return data if isinstance(data, dict) else {}
    except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError):
        return {}


def fim_proxy_status(config_path: str | None = None) -> dict:
    """Combined process + health view for the UI."""
    global _fim_proxy_process
    if _fim_proxy_process is not None and _fim_proxy_process.poll() is not None:
        _fim_proxy_process = None  # reaped
    host, port = fim_proxy_endpoint(config_path)
    # A plain TCP connect answers "is anything there" in milliseconds; only when
    # something is do we pay for /health and for asking the OS who owns the port
    # (a hung proxy still accepts connections, so it is not mistaken for stopped).
    listening = _port_is_listening(host, port)
    health = fim_proxy_health(config_path) if listening else {}
    owner = _listening_process(port) if listening else None
    started = _fim_proxy_process
    if owner is None and started is not None:
        process_state = f"Starting (pid {started.pid})"  # launched, not listening yet
    elif owner is None:
        process_state = "Stopped"
    elif _looks_like_fim_proxy(owner[1]):
        process_state = f"Running (pid {owner[0]})"
    else:
        process_state = f"Port {port} is in use by another program (pid {owner[0]})"
    return {
        "process_state": process_state,
        "endpoint": f"http://{host}:{port}",
        "listening": bool(health),
        "backend": health.get("backend", ""),
        "backend_mode": health.get("backend_mode", ""),
        "backend_url": health.get("backend_url", ""),
        "indexed_chunks": health.get("indexed_chunks"),
    }


def _tail(path: Path, lines: int = 12) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def fim_proxy_start(
    executable: str = "", config_path: str | None = None, workspace: str = ""
) -> str:
    """Start the proxy detached from this app. Raises RuntimeError with a
    user-facing reason when it cannot be started."""
    global _fim_proxy_process
    config = fim_proxy_config_path(config_path)
    if not Path(config).is_file():
        raise RuntimeError(f"Proxy config not found:\n{config}\n\nBrowse to your config.toml.")
    chosen = (executable or "").strip()
    resolved = str(Path(chosen).expanduser()) if chosen else find_fim_proxy_executable(config)
    if not resolved or not (Path(resolved).is_file() or shutil.which(resolved)):
        raise RuntimeError(
            f"Could not find the {FIM_PROXY_EXECUTABLE_NAME} executable"
            + (f":\n{resolved}" if resolved else ".")
            + "\n\nBrowse to it (usually in the proxy project's .venv)."
        )
    work = (workspace or "").strip()
    if work and not Path(work).expanduser().is_dir():
        raise RuntimeError(f"Workspace folder not found:\n{work}")
    host, port = fim_proxy_endpoint(config)
    if _port_is_listening(host, port):
        raise RuntimeError(
            f"Port {port} is already in use - the proxy may already be running. "
            "Use Refresh to check, or Stop Proxy first."
        )

    command = build_fim_proxy_command(resolved, config, work)
    log_path = fim_proxy_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        oversized = log_path.stat().st_size > 5 * 1024 * 1024
    except OSError:
        oversized = False
    detach: dict = (
        {
            "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        }
        if IS_WINDOWS
        else {"start_new_session": True}
    )
    with open(log_path, "wb" if oversized else "ab") as log:
        log.write(f"\n--- launcher start: {' '.join(command)}\n".encode("utf-8"))
        log.flush()
        try:
            process = subprocess.Popen(
                command,
                cwd=str(Path(work).expanduser()) if work else str(Path(config).parent),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=_child_env(),
                **detach,
            )
        except OSError as exc:
            raise RuntimeError(f"Could not start the proxy: {exc}") from exc
    _fim_proxy_process = process
    time.sleep(1.0)
    code = process.poll()
    if code is not None:
        _fim_proxy_process = None
        detail = _tail(log_path)
        raise RuntimeError(
            f"The proxy exited immediately (code {code}).\n\n{detail}\n\nFull log: {log_path}"
        )
    return f"FIM proxy starting (pid {process.pid}). Output: {log_path}"


def _terminate_pid(pid: int, grace: float = 8.0) -> None:
    if IS_WINDOWS:
        # /T takes the proxy's llama-server backend with it; there is no
        # graceful signal for a windowless detached process.
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return
    import signal

    try:
        os.kill(pid, signal.SIGTERM)  # lets the proxy stop its backend cleanly
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if not (Path("/proc") / str(pid)).exists():
            return
        if _fim_proxy_process is not None and _fim_proxy_process.pid == pid:
            if _fim_proxy_process.poll() is not None:
                return
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def fim_proxy_stop(config_path: str | None = None) -> str:
    """Stop whichever proxy holds the configured port.

    Works for a proxy this app started and for one started elsewhere, but only
    after checking the port owner really is the proxy: another program that
    happens to use the same port is left alone.
    """
    global _fim_proxy_process
    host, port = fim_proxy_endpoint(config_path)
    owner = _listening_process(port)
    if owner is None:
        started = _fim_proxy_process
        if started is not None and started.poll() is None:
            # Still starting up (not listening yet): stop the one we launched.
            _terminate_pid(started.pid)
            _fim_proxy_process = None
            return f"FIM proxy stopped (pid {started.pid})."
        _fim_proxy_process = None
        return "FIM proxy was not running."
    pid, command_line = owner
    if not _looks_like_fim_proxy(command_line):
        raise RuntimeError(
            f"Port {port} is held by another program (pid {pid}), not the FIM proxy. "
            "It was left running."
        )
    _terminate_pid(pid)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and _port_is_listening(host, port, timeout=0.3):
        time.sleep(0.2)
    if _fim_proxy_process is not None:
        try:
            _fim_proxy_process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        _fim_proxy_process = None
    if _port_is_listening(host, port, timeout=0.3):
        raise RuntimeError(f"The proxy (pid {pid}) did not release port {port}.")
    return f"FIM proxy stopped (pid {pid})."


def fim_proxy_restart(
    executable: str = "", config_path: str | None = None, workspace: str = ""
) -> str:
    fim_proxy_stop(config_path)
    time.sleep(0.5)
    fim_proxy_start(executable, config_path, workspace)
    return "FIM proxy restarted."


# --- fim-ghost VS Code extension config (ghost-text behavior) --------------
# The extension folder is version-suffixed (local.fim-ghost-<ver>), so glob it.
# The extension file-watches this JSON and reloads live — no proxy restart.
FIM_EXT_CONFIG_GLOB = str(
    Path.home() / ".vscode" / "extensions" / "local.fim-ghost*" / "fim.config.json"
)


def fim_ext_config_path() -> str | None:
    matches = sorted(glob.glob(FIM_EXT_CONFIG_GLOB))
    return matches[-1] if matches else None


def fim_ext_config_load() -> dict:
    path = fim_ext_config_path()
    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def fim_proxy_config_path(config_path: str | None = None) -> str:
    """Resolve the proxy config.toml to use: the given path, else the default."""
    chosen = (config_path or "").strip() or FIM_PROXY_CONFIG
    return str(Path(chosen).expanduser())


def fim_retrieval_enabled_get(config_path: str | None = None) -> bool:
    """Read [retrieval].enabled from the proxy config.toml (default True)."""
    try:
        import tomllib

        with open(fim_proxy_config_path(config_path), "rb") as handle:
            data = tomllib.load(handle)
        return bool(data.get("retrieval", {}).get("enabled", True))
    except (OSError, ValueError):
        return True


def fim_retrieval_enabled_set(value: bool, config_path: str | None = None) -> None:
    """Flip [retrieval].enabled in config.toml, preserving comments/formatting.

    Line-targeted (not a full TOML rewrite) so the surrounding comments survive.
    The proxy reads config.toml only at startup, so this needs a proxy restart.
    """
    token = "true" if value else "false"
    target = fim_proxy_config_path(config_path)
    with open(target, "r", encoding="utf-8") as handle:
        lines = handle.readlines()
    in_retrieval = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_retrieval = stripped == "[retrieval]"
            continue
        if in_retrieval and stripped.split("=", 1)[0].strip() == "enabled":
            lines[i] = f"enabled = {token}\n"
            break
    else:
        for i, line in enumerate(lines):
            if line.strip() == "[retrieval]":
                lines.insert(i + 1, f"enabled = {token}\n")
                break
        else:
            raise RuntimeError("[retrieval] section not found in config.toml")
    with open(target, "w", encoding="utf-8") as handle:
        handle.writelines(lines)


def fim_ext_config_save(values: dict) -> str:
    """Merge values into fim.config.json; the extension reloads it live."""
    path = fim_ext_config_path()
    if not path:
        raise RuntimeError(
            "fim-ghost extension config not found under ~/.vscode/extensions"
        )
    current = fim_ext_config_load()
    current.update(values)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(current, handle, indent=2)
        handle.write("\n")
    return path
