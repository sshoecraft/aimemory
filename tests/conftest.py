"""Shared fixtures. Tests that need embeddings use the real fastembed encoder
(built once per session); tests of pure bookkeeping run without one."""

import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from aimemory import Config, MemorySystem, embed


@pytest.fixture(scope="session")
def embedder():
    built = embed.build()
    if not built.available:
        pytest.skip("no embedding backend available")
    return built


@pytest.fixture
def config():
    cfg = Config()
    cfg.use_extractor = False
    cfg.explore = 0.0
    return cfg


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "memory.db")


@pytest.fixture
def plain(db_path, config):
    """A MemorySystem with no embedder and inline writes."""
    memory = MemorySystem.open(db_path, identity="tester", with_embedder=False,
                               config=config, background=False)
    yield memory
    memory.close()


@pytest.fixture
def semantic(db_path, config, embedder):
    """A MemorySystem with the real embedder and inline writes."""
    memory = MemorySystem.open(db_path, identity="tester", embedder=embedder,
                               config=config, background=False)
    yield memory
    memory.close()


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class JSONServer:
    """A small HTTP server whose responses a test scripts: the stand-in for an
    upstream model server or a model download host."""

    def __init__(self, handler):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                outer.requests.append(("GET", self.path, dict(self.headers), b""))
                status, headers, body = handler("GET", self.path, dict(self.headers), b"")
                self.reply(status, headers, body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                outer.requests.append(("POST", self.path, dict(self.headers), raw))
                status, headers, body = handler("POST", self.path, dict(self.headers), raw)
                self.reply(status, headers, body)

            def reply(self, status, headers, body):
                self.send_response(status)
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.port = free_port()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.port}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def json_server():
    servers = []

    def make(handler):
        server = JSONServer(handler)
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.close()


@pytest.fixture
def runtime_dir(tmp_path, monkeypatch):
    """A private XDG_RUNTIME_DIR, short enough for a Unix socket path."""
    import tempfile
    path = tempfile.mkdtemp(prefix="aim-")
    os.chmod(path, 0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return path
