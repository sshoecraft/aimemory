"""The extractor daemon: one model, one process, one socket, per system.

Guarantees, in the order they are established at start-up:

  1. **One instance.** An exclusive `flock` on `extractor.lock`, held for the
     life of the process. A second daemon cannot take it and exits at once. The
     kernel releases the lock when the process dies -- even on a crash or
     `kill -9` -- so a stale lock can never block a restart. The socket is only
     (re)bound while holding the lock, so unlinking a leftover socket is safe.
  2. **Private by default.** Per-user mode puts the socket in a 0700 directory
     checked to be ours, mode 0600. Shared and system modes use group access
     (mode 0660) plus an optional uid allow-list, checked per connection from
     the kernel's peer credentials.
  3. **One model.** Loaded once, after the lock. Every connection's requests go
     through one FIFO worker: a llama.cpp context is not thread-safe, and
     extraction is background work, so queueing costs no response latency.

The daemon never downloads anything. A missing model is a start-up error that
names the `fetch` command.
"""

import fcntl
import grp
import os
import queue
import signal
import socket

import sys
import threading
import time
from concurrent.futures import Future

from .. import __version__
from . import config as configuration
from . import labelling, protocol
from .client import peer_uid


class AlreadyRunning(RuntimeError):
    pass


def acquire_lock(lock_path):
    """Open and exclusively lock `lock_path`. Returns the open file (keep it).

    Opened with O_NOFOLLOW: in a shared directory a symlink planted at the
    lock's name would otherwise have the daemon truncate and write the file
    it points at."""
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    handle = os.fdopen(fd, "a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.seek(0)
        holder = handle.read().strip()
        handle.close()
        raise AlreadyRunning(f"an extractor already holds {lock_path}"
                             + (f" (pid {holder})" if holder else ""))
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


class Daemon:
    def __init__(self, config, backend=None, log=None):
        self.config = config
        self.backend = backend
        self.log = log or (lambda message: print(f"[aimemory-extractor] {message}",
                                                 flush=True))
        self.socket_path = configuration.socket_path(config, create=True)
        directory = os.path.dirname(self.socket_path)
        self.lock_path = os.path.join(directory, "extractor.lock")
        self.lock_handle = None
        self.server = None
        self.jobs = queue.Queue(maxsize=int(config.get("queue", 256)))
        self.running = False
        self.started = time.time()
        self.counters = {"connections": 0, "refused": 0, "extracted": 0, "failed": 0,
                         "slots": 0, "kept": 0, "busy": 0}
        self.counter_lock = threading.Lock()
        self.allow_uids = {int(u) for u in config.get("allow_uids") or []}

    # -- start-up --------------------------------------------------------------

    def start(self):
        directory = os.path.dirname(self.socket_path)
        os.makedirs(directory, exist_ok=True)
        self.lock_handle = acquire_lock(self.lock_path)

        if self.backend is None:
            from . import backends
            self.backend = backends.load(self.config)

        if os.path.exists(self.socket_path):
            # Safe: we hold the lock, so no live daemon owns this socket.
            os.unlink(self.socket_path)
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o177 if self.config["mode"] == "user" else 0o117)
        try:
            self.server.bind(self.socket_path)
        finally:
            os.umask(old_umask)
        os.chmod(self.socket_path, 0o600 if self.config["mode"] == "user" else 0o660)
        self.server.listen(64)
        self.running = True
        threading.Thread(target=self.worker, name="extractor-model", daemon=True).start()
        described = self.backend.describe()
        self.log(f"aimemory {__version__} extractor on {self.socket_path} "
                 f"({self.config['mode']} mode) backend={described.get('backend')} "
                 f"mode={described.get('mode')} "
                 f"device={(described.get('placement') or {}).get('device', '-')}")

    def serve_forever(self):
        try:
            while self.running:
                try:
                    conn, _ = self.server.accept()
                except OSError:
                    if not self.running:
                        break
                    raise
                threading.Thread(target=self.handle, args=(conn,), daemon=True).start()
        finally:
            self.stop()

    def stop(self):
        if not self.running and self.server is None:
            return
        self.running = False
        try:
            self.jobs.put_nowait(None)
        except queue.Full:
            pass
        if self.server is not None:
            try:
                self.server.close()
            except OSError:
                pass
            self.server = None
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass
        if self.backend is not None:
            self.backend.close()
        if self.lock_handle is not None:
            try:
                fcntl.flock(self.lock_handle.fileno(), fcntl.LOCK_UN)
                self.lock_handle.close()
            except OSError:
                pass
            self.lock_handle = None

    # -- who may connect ---------------------------------------------------------

    def allowed(self, conn):
        uid = peer_uid(conn)
        if uid is None:
            return False
        if uid in (os.getuid(), 0) or uid in self.allow_uids:
            return True
        if self.config["mode"] == "user":
            return False
        # Shared/system: membership of the socket's group, which is what its
        # 0660 permission grants, is the policy.
        try:
            gid = os.stat(self.socket_path).st_gid
            import pwd
            name = pwd.getpwuid(uid).pw_name
            group = grp.getgrgid(gid)
            return name in group.gr_mem or pwd.getpwuid(uid).pw_gid == gid
        except (KeyError, OSError):
            return False

    # -- connections ---------------------------------------------------------------

    def bump(self, name, n=1):
        with self.counter_lock:
            self.counters[name] += n

    def handle(self, conn):
        self.bump("connections")
        with conn:
            if not self.allowed(conn):
                self.bump("refused")
                try:
                    conn.sendall(protocol.encode({"ok": False, "error": "not allowed"}))
                except OSError:
                    pass
                return
            stream = conn.makefile("rb")
            while self.running:
                try:
                    message = protocol.read_line(stream)
                except protocol.ProtocolError as error:
                    # A malformed line gets a reason before the connection
                    # closes; a closed connection gets nothing.
                    if str(error) != "connection closed":
                        try:
                            conn.sendall(protocol.encode({"ok": False, "error": str(error)}))
                        except OSError:
                            pass
                    return
                except OSError:
                    return
                try:
                    reply = self.dispatch(message)
                except Exception as error:
                    reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
                try:
                    conn.sendall(protocol.encode(reply))
                except OSError:
                    return

    def hello(self):
        described = self.backend.describe()
        placement = described.get("placement") or {}
        return {"ok": True, "protocol": protocol.PROTOCOL, "version": __version__,
                "backend": described.get("backend"), "mode": described.get("mode"),
                "model": described.get("model"), "endpoint": described.get("endpoint"),
                "remote": bool(described.get("remote")), "device": placement.get("device"),
                "labels": list(protocol.LABELS), "labels_version": protocol.LABELS_VERSION}

    def dispatch(self, message):
        op = message.get("op")
        if op == "hello":
            try:
                spoken = int(message.get("protocol", -1))
            except (TypeError, ValueError):
                spoken = -1
            if spoken != protocol.PROTOCOL:
                return {"ok": False, "error": f"protocol {message.get('protocol')} "
                                              f"not supported (daemon: {protocol.PROTOCOL})"}
            return self.hello()
        if op == "status":
            with self.counter_lock:
                counters = dict(self.counters)
            out = self.hello()
            out.update({"uptime": round(time.time() - self.started, 1),
                        "queued": self.jobs.qsize(), "socket": self.socket_path,
                        "pid": os.getpid(), **counters})
            return out
        if op == "extract":
            text = message.get("text")
            if not isinstance(text, str):
                return {"ok": False, "error": "extract needs text"}
            future = Future()
            try:
                self.jobs.put_nowait((text, future))
            except queue.Full:
                self.bump("busy")
                return {"ok": False, "error": "extractor queue full"}
            try:
                spans = future.result()
            except Exception as error:
                return {"ok": False, "error": f"{type(error).__name__}: {error}"}
            return {"ok": True, "spans": [[s, e, label] for s, e, label in spans]}
        return {"ok": False, "error": f"unknown op {op!r}"}

    # -- the model worker ------------------------------------------------------------

    def extract(self, text):
        spans = []
        for window in labelling.slots(text):
            if not window:
                continue
            kept = self.backend.label(text, window)
            self.bump("slots", len(window))
            self.bump("kept", len(kept))
            spans.extend(labelling.to_spans(text, window, kept))
        return spans

    def worker(self):
        while True:
            item = self.jobs.get()
            if item is None:
                return
            text, future = item
            try:
                future.set_result(self.extract(text))
                self.bump("extracted")
            except Exception as error:
                self.bump("failed")
                future.set_exception(error)


def run(config, log=None):
    daemon = Daemon(config, log=log)
    try:
        daemon.start()
    except AlreadyRunning as error:
        print(f"[aimemory-extractor] {error}", file=sys.stderr)
        return 2
    except Exception as error:
        print(f"[aimemory-extractor] cannot start: {error}", file=sys.stderr)
        daemon.stop()
        return 1

    def shutdown(signum, frame):
        daemon.running = False
        try:
            daemon.server.close()
        except Exception:
            pass

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    daemon.serve_forever()
    return 0


__all__ = ["Daemon", "AlreadyRunning", "acquire_lock", "run"]
