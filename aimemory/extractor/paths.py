"""Where the extractor's socket, lock, config and models live.

Three modes, chosen by where the daemon puts its socket:

  per-user   $XDG_RUNTIME_DIR/aimemory/ (Linux), a private per-user dir on
             macOS ($TMPDIR), or /tmp/aimemory-<uid> made 0700 and checked to be
             ours. Any user, no privileges. One model per user.
  system     /run/aimemory/ (Linux) or /var/run/aimemory/ (macOS), created by an
             admin once. One model per system, enforced.
  shared     any directory a user names with `socket = ...` in extractor.toml
             and grants a group access to. Clients must list the owner's uid in
             AIMEM_EXTRACTOR_TRUST_UIDS -- a path anyone could have created
             proves nothing about who is listening on it.
"""

import os
import stat
import sys

SOCKET_NAME = "extractor.sock"
LOCK_NAME = "extractor.lock"


def is_macos():
    return sys.platform == "darwin"


def private_dir(path):
    """Create `path` 0700 if needed and confirm it is ours and private.

    Refuses a directory another user created first: under a shared parent like
    /tmp, whoever creates the path first could listen on our socket.
    """
    os.makedirs(path, mode=0o700, exist_ok=True)
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode):
        raise PermissionError(f"{path} is not a directory")
    if info.st_uid != os.getuid():
        raise PermissionError(f"{path} belongs to uid {info.st_uid}, not us")
    if info.st_mode & 0o077:
        os.chmod(path, 0o700)
    return path


def user_runtime_dir(create=False):
    base = os.environ.get("XDG_RUNTIME_DIR")
    if base and os.path.isdir(base):
        path = os.path.join(base, "aimemory")
    elif is_macos() and os.environ.get("TMPDIR"):
        # macOS gives every user a private TMPDIR under /var/folders.
        path = os.path.join(os.environ["TMPDIR"], "aimemory")
    else:
        path = f"/tmp/aimemory-{os.getuid()}"
    return private_dir(path) if create else path


def system_runtime_dir():
    return "/var/run/aimemory" if is_macos() else "/run/aimemory"


def user_socket(create=False):
    return os.path.join(user_runtime_dir(create), SOCKET_NAME)


def system_socket():
    return os.path.join(system_runtime_dir(), SOCKET_NAME)


def candidate_sockets(configured=""):
    """Sockets a client should try, in order."""
    if configured:
        return [configured]
    try:
        user = user_socket(create=False)
    except Exception:
        user = None
    return [path for path in (user, system_socket()) if path]


def admin_controlled(directory):
    """True when only root could have created what is in `directory`."""
    try:
        info = os.stat(directory)
    except OSError:
        return False
    return info.st_uid == 0 and not (info.st_mode & 0o022)


def config_files():
    """Lowest precedence first."""
    files = ["/etc/aimemory/extractor.toml"]
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    files.append(os.path.join(base, "aimemory", "extractor.toml"))
    return files


def user_config_file():
    return config_files()[-1]


def model_cache_dir():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "aimemory", "models")
