"""The proxy's request handling under hostile or broken input: each test is a
probe from tests/audit/probe_proxy.py that reproduced a defect."""

import json
import socket
import threading
from http.client import HTTPMessage
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from aimemory import Config
from aimemory.proxy import wire
from aimemory.proxy.__main__ import main as proxy_main
from aimemory.proxy.identity import Identities
from aimemory.proxy.server import Proxy, Server, valid_target


class Upstream(BaseHTTPRequestHandler):
    """Answers chat requests; a streamed request for model "die" sends one
    event, promises a chunk it never delivers and drops the connection."""

    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        Upstream.seen.append(("GET", self.path, dict(self.headers.items()), b""))
        self.reply(b'{"data": []}')

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        Upstream.seen.append(("POST", self.path, dict(self.headers.items()), raw))
        try:
            body = json.loads(raw)
        except ValueError:
            body = {}
        if body.get("stream") and body.get("model") == "die":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            event = b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n'
            self.wfile.write(b"%X\r\n%s\r\n" % (len(event), event))
            self.wfile.write(b"40\r\npartial")
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            self.close_connection = True
            return
        self.reply(json.dumps({"choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "ok"}}]}).encode())

    def reply(self, payload):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def upstream():
    Upstream.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def proxy_at(tmp_path, upstream):
    started = []

    def start(**kwargs):
        config = Config()
        config.use_extractor = False
        config.explore = 0.0
        identities = Identities(str(tmp_path / f"mem{len(started)}"), config,
                                with_embedder=False)
        identities.start_writes()
        proxy = Proxy(identities, config, upstream=upstream, **kwargs)
        server = Server(("127.0.0.1", 0), proxy)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        started.append((server, proxy))
        return server.server_address[1], proxy

    yield start
    for server, proxy in started:
        server.shutdown()
        server.server_close()
        proxy.writes.drain(5)
        proxy.writes.stop()
        proxy.close()


def raw_request(port, data, close_write=False, timeout=3.0):
    sock = socket.create_connection(("127.0.0.1", port))
    sock.sendall(data)
    if close_write:
        sock.shutdown(socket.SHUT_WR)
    sock.settimeout(timeout)
    out = b""
    try:
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            out += chunk
    except socket.timeout:
        pass
    sock.close()
    return out


def test_a_target_without_a_leading_slash_never_reaches_another_host(proxy_at):
    # "@host:port/x" appended to the upstream base made the userinfo of a URL
    # whose host was the attacker's, and the proxy fetched it.
    port, _ = proxy_at(upstream_key="SECRET")
    victim = socket.socket()
    victim.bind(("127.0.0.1", 0))
    victim.listen(1)
    victim.settimeout(0.5)
    reply = raw_request(port, b"GET @127.0.0.1:%d/steal HTTP/1.1\r\nHost: x\r\n"
                              b"Connection: close\r\n\r\n" % victim.getsockname()[1])
    assert reply.startswith(b"HTTP/1.1 400")
    with pytest.raises(socket.timeout):
        victim.accept()
    victim.close()


def test_valid_targets():
    assert valid_target("/v1/chat/completions")
    assert valid_target("/i/bot/v1/models?x=1")
    for bad in ("@evil/x", "http://evil/x", "//evil/x", "/v1/../admin", "/v1/%2e%2e/admin",
                "/a\\b", "/v1/x@evil"):
        assert not valid_target(bad), bad


def test_an_upstream_that_dies_mid_stream_ends_the_body_cleanly(proxy_at):
    port, _ = proxy_at()
    body = json.dumps({"model": "die", "stream": True,
                       "messages": [{"role": "user", "content": "hello"}]}).encode()
    reply = raw_request(port, b"POST /i/s/v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                              b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
                              % (len(body), body))
    head, _, rest = reply.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 200")
    # One status line, and the chunked body is terminated.
    assert b"HTTP/1.1" not in rest
    assert rest.endswith(b"0\r\n\r\n")


@pytest.mark.parametrize("header, status", [
    (b"Content-Length: -1", b"400"),
    (b"Content-Length: lots", b"400"),
    (b"Transfer-Encoding: chunked", b"411"),
])
def test_a_body_without_a_plain_length_is_refused(proxy_at, header, status):
    port, _ = proxy_at()
    before = len(Upstream.seen)
    payload = b'{"model":"m","messages":[{"role":"user","content":"' + b"x" * 2000 + b'"}]}'
    reply = raw_request(port, b"POST /i/n/v1/chat/completions HTTP/1.1\r\nHost: x\r\n" + header +
                        b"\r\n\r\n" + payload, close_write=True)
    assert reply.split(b"\r\n", 1)[0].split(b" ")[1] == status
    assert len(Upstream.seen) == before


def test_credentials_are_replaced_whatever_their_case(proxy_at):
    _, proxy = proxy_at(upstream_key="UPSTREAM")
    headers = HTTPMessage()
    headers["authorization"] = "Bearer CLIENT"
    headers["X-Api-Key"] = "CLIENT-X"
    out = proxy.upstream_headers(wire.ANTHROPIC, headers)
    assert {k.lower(): v for k, v in out.items() if k.lower() in ("authorization", "x-api-key")} \
        == {"x-api-key": "UPSTREAM"}
    out = proxy.upstream_headers(wire.OPENAI, headers)
    assert {k.lower(): v for k, v in out.items() if k.lower() in ("authorization", "x-api-key")} \
        == {"authorization": "Bearer UPSTREAM"}


def test_a_proxy_key_never_reaches_the_upstream(proxy_at):
    _, proxy = proxy_at(api_key="PROXY")
    headers = HTTPMessage()
    headers["x-api-key"] = "PROXY"
    assert proxy.authorized(headers, "default")
    out = proxy.upstream_headers(wire.ANTHROPIC, headers)
    assert not any(k.lower() in ("authorization", "x-api-key") for k in out)


def test_anthropic_side_routes_get_the_anthropic_credential(proxy_at):
    port, _ = proxy_at(upstream_key="UPSTREAM")
    httpx.post(f"http://127.0.0.1:{port}/i/h/v1/messages/count_tokens",
               json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    sent = {k.lower(): v for k, v in Upstream.seen[-1][2].items()}
    assert sent.get("x-api-key") == "UPSTREAM" and "authorization" not in sent


def test_inside_an_openai_tool_loop_no_block_lands_in_an_old_message(proxy_at):
    port, proxy = proxy_at()
    base = f"http://127.0.0.1:{port}"
    httpx.post(f"{base}/i/loop/aimemory/end", json={"episode": "seed", "messages": [
        {"role": "user", "content": "The gateway service deploys with the blue-green script."}]})
    proxy.writes.drain(10)
    loop = [{"role": "user", "content": "Deploy the gateway service."},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "deploy",
                                                              "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "started"}]
    httpx.post(f"{base}/i/loop/v1/chat/completions", json={"model": "m", "messages": loop})
    sent = json.loads(Upstream.seen[-1][3])["messages"]
    assert not any(wire.BEGIN in (m.get("content") or "") for m in sent)
    # The turn's first request still gets one.
    httpx.post(f"{base}/i/loop/v1/chat/completions", json={"model": "m", "messages": loop[:1]})
    sent = json.loads(Upstream.seen[-1][3])["messages"]
    assert wire.BEGIN in sent[0]["content"]


def test_health_says_little_without_the_key(proxy_at):
    port, _ = proxy_at(api_key="PROXY")
    base = f"http://127.0.0.1:{port}"
    assert set(httpx.get(f"{base}/health").json()) == {"status", "version"}
    full = httpx.get(f"{base}/health", headers={"Authorization": "Bearer PROXY"}).json()
    assert "upstream" in full


def test_an_idle_connection_is_closed(proxy_at, monkeypatch):
    from aimemory.proxy import server as server_module
    monkeypatch.setattr(server_module.Handler, "timeout", 0.3)
    port, _ = proxy_at()
    sock = socket.create_connection(("127.0.0.1", port))
    sock.settimeout(3.0)
    assert sock.recv(1) == b""        # closed by the proxy, not timed out here
    sock.close()


def test_the_cli_will_not_listen_openly_without_a_key(capsys):
    assert proxy_main(["--upstream", "http://127.0.0.1:9", "--host", "0.0.0.0"]) == 2
    assert "refusing to listen" in capsys.readouterr().err


def test_a_refused_extractor_is_never_discovered_again(monkeypatch):
    from aimemory.extractor import client as client_module
    from aimemory.proxy.__main__ import build_extractor

    class Daemon(client_module.ExtractorClient):
        def connection(self):
            raise client_module.SameServer("backend is the upstream")

    monkeypatch.setattr(client_module.ExtractorClient, "discover",
                        classmethod(lambda cls, config: Daemon("/nonexistent")))
    config = Config()
    config.use_extractor = True
    assert build_extractor(config, "http://127.0.0.1:8000") is None
    assert config.use_extractor is False


def test_a_daemon_reached_later_is_checked_against_the_upstream():
    from aimemory.extractor import client as client_module
    assert client_module.same_server("http://localhost:8000/v1", "http://127.0.0.1:8000")
    assert not client_module.same_server("http://localhost:8001", "http://127.0.0.1:8000")
    assert issubclass(client_module.SameServer, client_module.protocol.ProtocolError)
