"""Audit probes for the extractor runtime. Socket lives under the scratch dir (relative
path, cwd = scratch), fake teacher on port 18103."""
import json
import os
import socket
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from aimemory import Config
from aimemory.extractor import config as configuration
from aimemory.extractor.backends import OpenAIBackend
from aimemory.extractor.daemon import Daemon
from aimemory.proxy.__main__ import build_extractor
from aimemory.proxy.identity import Identities

TEACHER = 18103
calls = []


class Teacher(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        calls.append(json.loads(raw)["messages"][-1]["content"])
        lines = json.loads(raw)["messages"][-1]["content"].splitlines()
        keep = [{"slot": int(l[1:l.index("]")]), "label": "preference"} for l in lines if "prefer" in l]
        body = json.dumps({"choices": [{"message": {"content": json.dumps({"keep": keep})}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def rawsock(path, lines):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5)
    s.connect(path)
    out = []
    for line in lines:
        s.sendall(line)
        try:
            out.append(s.recv(65536))
        except socket.timeout:
            out.append(b"<timeout>")
    s.close()
    return out


def main():
    os.chdir(os.environ["SCRATCH"])
    os.makedirs("rt", mode=0o700, exist_ok=True)
    teacher = ThreadingHTTPServer(("127.0.0.1", TEACHER), Teacher)
    threading.Thread(target=teacher.serve_forever, daemon=True).start()

    cfg = configuration.load(files=[], environ={})
    cfg["backend"] = "openai"
    cfg["socket"] = "rt/extractor.sock"
    cfg["openai"] = dict(cfg["openai"], base_url=f"http://127.0.0.1:{TEACHER}", model="t")
    daemon = Daemon(cfg, backend=OpenAIBackend(cfg["openai"]), log=lambda m: None)
    daemon.start()
    threading.Thread(target=daemon.serve_forever, daemon=True).start()
    try:
        print("== 1. proxy refuses an extractor whose backend is the upstream ... and then?")
        lib = Config()
        lib.extractor_socket = "rt/extractor.sock"
        lib.explore = 0.0
        refused = build_extractor(lib, f"http://127.0.0.1:{TEACHER}")
        print("  build_extractor returned:", refused)
        ids = Identities(tempfile.mkdtemp(dir="."), lib, with_embedder=False, extractor=refused)
        ids.start_writes()
        mem = ids.memory("x")
        n = len(calls)
        mem.ingest_async([("user", "Hello. I prefer short answers.")], source="t", seq_start=0)
        ids.writes.drain(10)
        print("  requests reaching the 'upstream' teacher after refusal:", len(calls) - n)
        print("  memories:", [(m.text, m.kind) for m in ids.memory("x").all()])
        ids.writes.stop()

        print("== 2. protocol robustness")
        print("  hello protocol='abc':", rawsock(cfg["socket"], [b'{"op":"hello","protocol":"abc"}\n']))
        print("  not JSON:", rawsock(cfg["socket"], [b"garbage\n"]))
        print("  extract text=123:", rawsock(cfg["socket"], [b'{"op":"extract","text":123}\n']))
        print("  daemon still answers status:",
              rawsock(cfg["socket"], [b'{"op":"status"}\n'])[0][:80])
        print("  socket mode:", oct(os.stat(cfg["socket"]).st_mode & 0o777))
    finally:
        daemon.running = False
        try:
            daemon.server.close()
        except Exception:
            pass
        teacher.shutdown()


if __name__ == "__main__":
    main()
