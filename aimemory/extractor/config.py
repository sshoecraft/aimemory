"""extractor.toml: what the daemon runs against.

Resolution, highest precedence first: environment (AIMEM_EXTRACTOR_*), the
user's `$XDG_CONFIG_HOME/aimemory/extractor.toml`, `/etc/aimemory/extractor.toml`,
built-in defaults.

    backend = "gguf"          # "none" | "openai" | "gguf" | "mlx"
    device  = "auto"          # "auto" | "cpu" | "gpu"
    mode    = "user"          # "user" | "system" | "shared"
    socket  = ""              # shared mode: the socket path to listen on
    allow_uids = []           # shared/system: extra uids allowed to connect

    [gguf]
    model   = "/path/to/extractor.Q8_0.gguf"   # a fetched model, or any GGUF
    threads = 0                                # 0 = llama.cpp's choice
    n_ctx   = 4096
    gpu_min_free_mb = 6000    # below this much FREE GPU memory, run on CPU

    [mlx]
    model = "/path/to/extractor-mlx"

    [openai]
    base_url    = "https://api.openai.com/v1"
    model       = "gpt-..."
    api_key_env = "OPENAI_API_KEY"   # the NAME of an env var holding the key

    [fetch]                    # what `aimemory-extractor fetch` downloads
    repo     = "owner/name"
    revision = "main"
    files    = { "extractor.Q8_0.gguf" = "<sha256>", "aimemory_labels.json" = "<sha256>" }

The default backend is "none": no model is downloaded or run until someone
configures one. A key written into the file itself (`api_key = ...`) is
accepted only when the file is readable by its owner alone.
"""

import os
import stat
import tomllib

from . import paths

DEFAULTS = {
    "backend": "none",
    "device": "auto",
    "mode": "user",
    "socket": "",
    "allow_uids": [],
    "queue": 256,
    "gguf": {"model": "", "threads": 0, "n_ctx": 4096, "gpu_min_free_mb": 6000},
    "mlx": {"model": ""},
    "openai": {"base_url": "", "model": "", "api_key_env": "OPENAI_API_KEY",
               "timeout": 120.0, "extra": {}},
    "fetch": {"repo": "", "revision": "main", "files": {}},
}

BACKENDS = ("none", "openai", "gguf", "mlx")
MODES = ("user", "system", "shared")


class ConfigError(ValueError):
    pass


def merge(base, extra):
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def check_key_file(path, data):
    """Refuse a file holding a key that others can read."""
    holds_key = bool((data.get("openai") or {}).get("api_key"))
    if not holds_key:
        return
    mode = os.stat(path).st_mode
    if mode & (stat.S_IRGRP | stat.S_IROTH):
        raise ConfigError(
            f"{path} holds an API key and is readable by others (mode {oct(mode & 0o777)}). "
            "chmod 600 it, or use api_key_env instead.")


def load(files=None, environ=None):
    """The effective configuration as a dict, plus `sources` (files read)."""
    environ = os.environ if environ is None else environ
    config = dict(DEFAULTS)
    sources = []
    for path in (files if files is not None else paths.config_files()):
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as handle:
            try:
                data = tomllib.load(handle)
            except tomllib.TOMLDecodeError as error:
                raise ConfigError(f"{path}: {error}") from error
        check_key_file(path, data)
        config = merge(config, data)
        sources.append(path)

    overrides = {
        "AIMEM_EXTRACTOR_BACKEND": ("backend",),
        "AIMEM_EXTRACTOR_DEVICE": ("device",),
        "AIMEM_EXTRACTOR_MODE": ("mode",),
        "AIMEM_EXTRACTOR_SOCKET": ("socket",),
        "AIMEM_EXTRACTOR_MODEL": None,          # applies to the chosen backend
        "AIMEM_EXTRACTOR_BASE_URL": ("openai", "base_url"),
        "AIMEM_EXTRACTOR_OPENAI_MODEL": ("openai", "model"),
    }
    for name, path in overrides.items():
        value = environ.get(name)
        if not value:
            continue
        if path is None:
            backend = config["backend"]
            if backend in ("gguf", "mlx"):
                config[backend] = dict(config[backend], model=value)
            continue
        if len(path) == 1:
            config[path[0]] = value
        else:
            config[path[0]] = dict(config[path[0]], **{path[1]: value})

    validate(config)
    config["sources"] = sources
    return config


def validate(config):
    if config["backend"] not in BACKENDS:
        raise ConfigError(f"backend must be one of {BACKENDS}, not {config['backend']!r}")
    if config["mode"] not in MODES:
        raise ConfigError(f"mode must be one of {MODES}, not {config['mode']!r}")
    if config["device"] not in ("auto", "cpu", "gpu"):
        raise ConfigError(f"device must be auto, cpu or gpu, not {config['device']!r}")
    if config["mode"] == "shared" and not config["socket"]:
        raise ConfigError("mode = \"shared\" needs socket = \"/path/to/extractor.sock\"")
    backend = config["backend"]
    if backend in ("gguf", "mlx") and not config[backend]["model"]:
        raise ConfigError(f"backend = \"{backend}\" needs [{backend}] model = \"...\"")
    if backend == "openai":
        section = config["openai"]
        if not section["base_url"] or not section["model"]:
            raise ConfigError("backend = \"openai\" needs [openai] base_url and model")


def socket_path(config, create=False):
    """Where this daemon listens."""
    if config["mode"] == "shared" or config["socket"]:
        return config["socket"]
    if config["mode"] == "system":
        directory = paths.system_runtime_dir()
        if create:
            os.makedirs(directory, exist_ok=True)
        return os.path.join(directory, paths.SOCKET_NAME)
    return paths.user_socket(create=create)


def api_key(config):
    section = config["openai"]
    if section.get("api_key"):
        return section["api_key"]
    name = section.get("api_key_env") or ""
    return os.environ.get(name, "") if name else ""
