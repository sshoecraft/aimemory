"""Idle keep-alive / never-completed connections hold proxy slots forever. Port 18110."""
import os
import socket
import sys
import tempfile
import threading
import time

import httpx

sys.path.insert(0, os.path.dirname(__file__))
from probe_proxy import make_proxy  # noqa: E402
from aimemory.proxy.server import Server  # noqa: E402

PORT = 18110


def main():
    proxy = make_proxy(tempfile.mkdtemp(dir=os.environ["SCRATCH"]))
    srv = Server(("127.0.0.1", PORT), proxy, max_connections=4)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    idle = []
    for _ in range(4):
        s = socket.create_connection(("127.0.0.1", PORT))
        s.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n")  # headers never finished
        idle.append(s)
    time.sleep(0.5)
    r = httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=5)
    print("after 4 half-open connections, a real client gets:", r.status_code, r.text[:60])
    time.sleep(10)
    r = httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=5)
    print("10 s later:", r.status_code, "| in flight:", srv.in_flight())
    for s in idle:
        s.close()
    srv.shutdown()
    srv.server_close()
    proxy.writes.stop()
    proxy.close()


if __name__ == "__main__":
    main()
