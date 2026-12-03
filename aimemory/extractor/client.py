"""The library's side of the extractor: stdlib only, never loads a model.

`ExtractorClient.discover()` returns a client when a daemon socket exists, else
None -- and capture then stores plain chunks. Any failure at extract time (the
daemon went away, timed out, answered nonsense) returns None for that message,
so capture falls back to chunks for it; the client then backs off before trying
the daemon again. Memory never stops working because the extractor did.

Before trusting a daemon, the client checks who is on the other end of the
socket: its own uid, a daemon in an admin-controlled directory, or a uid listed
in AIMEM_EXTRACTOR_TRUST_UIDS. A socket path is not proof of anything when the
directory holding it was writable by someone else.
"""

import os
import socket
import struct
import sys
import threading
import time

from . import paths, protocol

BACKOFF_SECONDS = 60.0


def peer_uid(sock):
    """The uid of the process on the other end of a Unix socket, or None."""
    try:
        if sys.platform.startswith("linux"):
            creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED,
                                    struct.calcsize("3i"))
            _, uid, _ = struct.unpack("3i", creds)
            return uid
        if sys.platform == "darwin":
            # LOCAL_PEERCRED (SOL_LOCAL=0, LOCAL_PEERCRED=1): struct xucred
            # { u_int cr_version; uid_t cr_uid; ... }.
            creds = sock.getsockopt(0, 1, 76)
            return struct.unpack_from("II", creds)[1]
    except OSError:
        return None
    return None


def trusted_uids():
    raw = os.environ.get("AIMEM_EXTRACTOR_TRUST_UIDS", "")
    out = set()
    for part in raw.replace(" ", "").split(","):
        if part.isdigit():
            out.add(int(part))
    return out


def peer_trusted(sock, path):
    uid = peer_uid(sock)
    if uid is None:
        return False, "cannot read the daemon's uid"
    if uid == os.getuid():
        return True, ""
    if paths.admin_controlled(os.path.dirname(os.path.abspath(path))):
        return True, ""
    if uid in trusted_uids():
        return True, ""
    return False, f"daemon runs as uid {uid}, which is not trusted"


class SameServer(protocol.ProtocolError):
    """The daemon's backend is the server this process must not load. A
    protocol error, so `extract` falls back to plain chunks."""


def same_server(a, b):
    """True when two base URLs point at the same host and port."""
    from urllib.parse import urlsplit

    def key(url):
        parts = urlsplit(url if "://" in url else f"http://{url}")
        port = parts.port or (443 if parts.scheme == "https" else 80)
        host = (parts.hostname or "").lower()
        if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
            host = "localhost"
        return host, port
    return key(a) == key(b)


class ExtractorClient:
    def __init__(self, path, allow_remote=False, timeout=60.0, avoid=""):
        self.path = path
        self.allow_remote = allow_remote
        # A base URL whose server the daemon's backend must not be: the model
        # an app is using (the proxy's upstream). An extractor there competes
        # for that model's cache. Checked on every connection, not only the
        # first: a daemon that was down at startup is met here later.
        self.avoid = avoid
        self.timeout = timeout
        self.local = threading.local()
        self.lock = threading.Lock()
        self.hello = None
        self.refused = ""
        self.down_until = 0.0
        self.failures = 0
        self.extracted = 0

    @classmethod
    def discover(cls, config):
        for path in paths.candidate_sockets(config.extractor_socket):
            if os.path.exists(path):
                return cls(path, allow_remote=config.allow_remote_extractor)
        return None

    # -- connection ----------------------------------------------------------

    def connection(self):
        conn = getattr(self.local, "conn", None)
        if conn is not None:
            return conn
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(self.path)
            ok, why = peer_trusted(sock, self.path)
            if not ok:
                raise protocol.ProtocolError(why)
            stream = sock.makefile("rb")
            sock.sendall(protocol.encode({"op": "hello", "protocol": protocol.PROTOCOL}))
            hello = protocol.read_line(stream)
            if not hello.get("ok"):
                raise protocol.ProtocolError(hello.get("error") or "hello refused")
            if int(hello.get("protocol", -1)) != protocol.PROTOCOL:
                raise protocol.ProtocolError(
                    f"daemon speaks protocol {hello.get('protocol')}, "
                    f"this library speaks {protocol.PROTOCOL}")
            if hello.get("labels_version") != protocol.LABELS_VERSION:
                raise protocol.ProtocolError("daemon's label set differs from this library's")
            if hello.get("remote") and not self.allow_remote:
                raise protocol.ProtocolError(
                    "daemon sends text off this machine (backend "
                    f"{hello.get('backend')}); set AIMEM_ALLOW_REMOTE_EXTRACTOR=1 to allow")
            endpoint = hello.get("endpoint")
            if self.avoid and endpoint and same_server(endpoint, self.avoid):
                raise SameServer(
                    f"the daemon's backend ({endpoint}) is the server this process fronts "
                    f"({self.avoid}); point the extractor at a different server")
        except Exception:
            sock.close()
            raise
        with self.lock:
            self.hello = hello
        self.local.conn = (sock, stream)
        return self.local.conn

    def drop(self):
        conn = getattr(self.local, "conn", None)
        self.local.conn = None
        if conn:
            try:
                conn[1].close()
                conn[0].close()
            except OSError:
                pass

    def request(self, message):
        sock, stream = self.connection()
        sock.sendall(protocol.encode(message))
        reply = protocol.read_line(stream)
        if not reply.get("ok"):
            raise protocol.ProtocolError(reply.get("error") or "request refused")
        return reply

    # -- calls -----------------------------------------------------------------

    def available(self):
        return time.time() >= self.down_until

    def extract(self, text):
        """[(start, end, label)] for the spans worth keeping, or None when the
        daemon cannot answer (the caller then stores plain chunks)."""
        if not self.available():
            return None
        try:
            reply = self.request({"op": "extract", "text": text})
            spans = protocol.validate_spans(reply.get("spans"), len(text))
            with self.lock:
                self.extracted += 1
                self.failures = 0
                self.refused = ""
            return spans
        except protocol.ProtocolError as error:
            self.fail(str(error))
        except OSError as error:
            self.fail(f"{type(error).__name__}: {error}")
        return None

    def fail(self, why):
        self.drop()
        with self.lock:
            self.failures += 1
            self.refused = why
            self.down_until = time.time() + BACKOFF_SECONDS

    def status(self):
        return self.request({"op": "status"})

    def describe(self):
        with self.lock:
            if self.hello is None:
                state = f"not connected ({self.refused})" if self.refused else "not connected"
                return {"socket": self.path, "state": state}
            return {"socket": self.path, "backend": self.hello.get("backend"),
                    "model": self.hello.get("model"), "device": self.hello.get("device"),
                    "extracted": self.extracted, "failures": self.failures,
                    "last_error": self.refused or None}
