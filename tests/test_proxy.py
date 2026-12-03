"""The proxy and memory service, against a scripted upstream server."""

import json
import threading
import time

import httpx
import pytest

from aimemory import Config
from aimemory.proxy.identity import Identities, normalize
from aimemory.proxy.server import Proxy, Server, episode_id, split_identity


def completion(text):
    return {"id": "x", "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}]}


@pytest.fixture
def upstream(json_server):
    def handler(method, path, headers, raw):
        if path.endswith("/chat/completions"):
            return 200, {"Content-Type": "application/json"}, \
                json.dumps(completion("upstream reply")).encode()
        if path.endswith("/messages"):
            body = {"id": "m", "type": "message", "role": "assistant",
                    "content": [{"type": "text", "text": "upstream reply"}],
                    "stop_reason": "end_turn"}
            return 200, {"Content-Type": "application/json"}, json.dumps(body).encode()
        return 200, {"Content-Type": "application/json"}, b'{"data": []}'
    return json_server(handler)


@pytest.fixture
def proxy_url(tmp_path, upstream, embedder):
    def start(identity_keys=None):
        config = Config()
        config.use_extractor = False
        config.explore = 0.0
        identities = Identities(str(tmp_path / "mem"), config, embedder=embedder)
        identities.start_writes()
        proxy = Proxy(identities, config, upstream=upstream.url, identity="default",
                      identity_keys=identity_keys)
        server = Server(("127.0.0.1", 0), proxy)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        started.append((server, proxy))
        return f"http://127.0.0.1:{server.server_address[1]}", proxy

    started = []
    yield start
    for server, proxy in started:
        server.shutdown()
        server.server_close()
        proxy.writes.drain(5)
        proxy.writes.stop()
        proxy.close()


def forwarded_messages(upstream, index=-1):
    posts = [r for r in upstream.requests if r[0] == "POST"]
    return json.loads(posts[index][3])["messages"]


def test_split_identity_and_normalize():
    assert split_identity("/i/aitrader/v1/chat/completions") == ("aitrader", "/v1/chat/completions")
    assert split_identity("/v1/messages") == (None, "/v1/messages")
    assert split_identity("/i/bot/v1/models?x=1") == ("bot", "/v1/models?x=1")
    assert normalize("../../etc/passwd") == "etc-passwd"
    assert episode_id("a", "s", "u") == episode_id("a", "s", "u") != episode_id("b", "s", "u")


def test_identity_in_the_url_selects_the_database(proxy_url, upstream, tmp_path):
    url, proxy = proxy_url()
    for name, fact in (("alice", "Alice's laptop is the grey ThinkPad on desk four."),
                       ("bob", "Bob's laptop is the silver MacBook in the server room.")):
        reply = httpx.post(f"{url}/i/{name}/v1/chat/completions", json={
            "model": "m", "messages": [{"role": "user", "content": fact}]})
        assert reply.status_code == 200
    proxy.writes.drain(10)
    assert (tmp_path / "mem" / "alice.db").exists() and (tmp_path / "mem" / "bob.db").exists()

    reply = httpx.post(f"{url}/i/alice/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "Which laptop does Alice use?"}]})
    sent = forwarded_messages(upstream)[-1]["content"]
    assert "grey ThinkPad" in sent and "MacBook" not in sent
    assert reply.headers["X-AIMemory-Identity"] == "alice"
    assert reply.headers["X-AIMemory-Episode"] and reply.headers["X-AIMemory-Request"]


@pytest.fixture
def slow_upstream(json_server):
    """An upstream that takes as long as a model to answer."""
    def handler(method, path, headers, raw):
        time.sleep(0.5)
        return 200, {"Content-Type": "application/json"}, \
            json.dumps(completion("upstream reply")).encode()
    return json_server(handler)


def test_next_request_sees_the_turn_just_answered(tmp_path, slow_upstream, embedder):
    # A client sends its next request the moment a reply arrives -- an agent
    # opening a new conversation does exactly this. No drain in between: the
    # turn must already be retrievable, as it is by the time any reply returns.
    config = Config()
    config.use_extractor = False
    config.explore = 0.0
    identities = Identities(str(tmp_path / "mem"), config, embedder=embedder)
    identities.start_writes()
    proxy = Proxy(identities, config, upstream=slow_upstream.url, identity="default")
    server = Server(("127.0.0.1", 0), proxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/i/quick/v1/chat/completions"
    # One client, as an app holds one: `httpx.post` builds a client per call,
    # and that alone is slower than the capture write, which hid the race.
    client = httpx.Client(timeout=10)
    try:
        client.post(url, json={"model": "m", "messages": [
            {"role": "user", "content": "My staging host is called wren and runs Debian 13."}]})
        client.post(url, json={"model": "m", "messages": [
            {"role": "user", "content": "What is my staging host called?"}]})
        # The question never says "wren"; only the injected block can.
        assert "wren" in forwarded_messages(slow_upstream)[-1]["content"]
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        proxy.writes.drain(5)
        proxy.writes.stop()
        proxy.close()


def test_capture_header_off_keeps_the_turn_out_of_memory(proxy_url, upstream):
    url, proxy = proxy_url()
    httpx.post(f"{url}/i/pages/v1/chat/completions",
               headers={"X-AIMemory-Capture": "off"},
               json={"model": "m", "messages": [
                   {"role": "user", "content": "STATUS PAGE: ticket 112 is open and unfinished."}]})
    httpx.post(f"{url}/i/pages/v1/chat/completions", json={"model": "m", "messages": [
        {"role": "user", "content": "I prefer to close tickets before starting new ones."}]})
    proxy.writes.drain(10)
    texts = [m.text for m in proxy.identities.memory("pages").all()]
    assert texts == ["I prefer to close tickets before starting new ones."]
    # The header is the proxy's; the upstream never sees it.
    assert not any(k.lower().startswith("x-aimemory") for k in upstream.requests[0][2])


def test_query_header_is_what_recall_searches_with(proxy_url, upstream):
    url, proxy = proxy_url()
    httpx.post(f"{url}/i/cue/v1/chat/completions", json={"model": "m", "messages": [
        {"role": "user", "content": "The harbor master's name is Odile Brask."}]})
    proxy.writes.drain(10)
    reply = httpx.post(f"{url}/i/cue/v1/chat/completions",
                       headers={"X-AIMemory-Query": "who is the harbor master"},
                       json={"model": "m", "messages": [
                           {"role": "user", "content": "PAGE 17: weather clear, tide low."}]})
    request_id = reply.headers["X-AIMemory-Request"]
    memory = proxy.identities.memory("cue")
    query = memory.store.db.execute("SELECT query FROM requests WHERE request_id=?",
                                    (request_id,)).fetchone()["query"]
    assert query == "who is the harbor master"
    assert "Odile Brask" in forwarded_messages(upstream)[-1]["content"]
    assert not any(k.lower().startswith("x-aimemory") for k in upstream.requests[-1][2])


def test_path_beats_header(proxy_url, upstream):
    url, proxy = proxy_url()
    reply = httpx.post(f"{url}/i/pathname/v1/chat/completions",
                       headers={"X-AIMemory-Identity": "headername"},
                       json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert reply.headers["X-AIMemory-Identity"] == "pathname"
    # The memory header never reaches the upstream.
    assert not any(k.lower().startswith("x-aimemory") for k in upstream.requests[-1][2])


def test_system_prompt_is_byte_identical(proxy_url, upstream):
    url, proxy = proxy_url()
    httpx.post(f"{url}/i/s/v1/chat/completions", json={"model": "m", "messages": [
        {"role": "user", "content": "Our on-call rotation changes every Monday at 9am."}]})
    proxy.writes.drain(10)
    system = "You are a careful assistant.\nAlways cite sources."
    httpx.post(f"{url}/i/s/v1/chat/completions", json={"model": "m", "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": "When does the on-call rotation change?"}]})
    sent = forwarded_messages(upstream)
    assert sent[0] == {"role": "system", "content": system}
    assert "every Monday" in sent[-1]["content"]


def test_openai_tool_results_are_recorded_once_across_resends(proxy_url, upstream):
    url, proxy = proxy_url()
    messages = [
        {"role": "user", "content": "Deploy the gateway please."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "deploy", "arguments": "{\"service\": \"gateway\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "deployed v41"},
    ]
    for _ in range(3):
        httpx.post(f"{url}/i/tools/v1/chat/completions", json={"model": "m", "messages": messages})
    proxy.writes.drain(10)
    memory = proxy.identities.memory("tools")
    events = memory.events(kind="tool_result")
    assert len(events) == 1
    data = json.loads(events[0]["data"])
    assert data["name"] == "deploy" and data["arguments"] == {"service": "gateway"}
    assert data["is_error"] is None


def test_anthropic_tool_error_becomes_a_failure_outcome(proxy_url, upstream):
    url, proxy = proxy_url()
    body = {"model": "m", "max_tokens": 100, "messages": [
        {"role": "user", "content": "Restart the cache node."},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "tu_1", "name": "restart", "input": {"node": "c3"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu_1", "content": "node not found",
             "is_error": True}]},
    ]}
    reply = httpx.post(f"{url}/i/anth/v1/messages", json=body)
    assert reply.status_code == 200
    memory = proxy.identities.memory("anth")
    outcomes = memory.store.db.execute("SELECT result, origin FROM outcomes").fetchall()
    assert [(r["result"], r["origin"]) for r in outcomes] == [("failure", "tool")]
    # Nothing is attached to a tool-result turn.
    assert forwarded_messages(upstream)[-1]["content"][0]["type"] == "tool_result"


def test_outcome_reported_by_episode_header_credits_the_injection(proxy_url, upstream):
    url, proxy = proxy_url()
    httpx.post(f"{url}/i/o/v1/chat/completions", json={"model": "m", "messages": [
        {"role": "user", "content": "The release branch is always named release/next."}]})
    proxy.writes.drain(10)
    reply = httpx.post(f"{url}/i/o/v1/chat/completions", json={"model": "m", "messages": [
        {"role": "user", "content": "What is the release branch called?"}]})
    episode = reply.headers["X-AIMemory-Episode"]
    result = httpx.post(f"{url}/i/o/aimemory/outcome",
                        json={"episode": episode, "result": "success", "evidence": "ci"})
    assert result.status_code == 200 and result.json()["ok"]
    proxy.writes.drain(10)
    stats = httpx.get(f"{url}/i/o/aimemory/stats").json()
    assert stats["outcomes"] == 1 and stats["learning"]["stage"] == "similarity"
    memory = proxy.identities.memory("o")
    injected = memory.store.db.execute(
        "SELECT COUNT(*) FROM injections WHERE episode_id=?", (episode,)).fetchone()[0]
    assert injected >= 1


def test_the_reply_is_read_for_which_injected_memory_it_used(tmp_path, json_server, embedder):
    # The memory carries enough words of its own (release/next, 02:00, the
    # cutter bot, bastion-7) for the detector's thresholds: with fewer than
    # three distinctive tokens left after the question's words are removed,
    # it abstains rather than guess.
    def handler(method, path, headers, raw):
        return 200, {"Content-Type": "application/json"}, json.dumps(completion(
            "It is release/next, cut from main every Thursday at 02:00 by the cutter bot "
            "on bastion-7.")).encode()

    upstream = json_server(handler)
    config = Config()
    config.use_extractor = False
    config.explore = 0.0
    identities = Identities(str(tmp_path / "mem"), config, embedder=embedder)
    identities.start_writes()
    proxy = Proxy(identities, config, upstream=upstream.url, identity="default")
    server = Server(("127.0.0.1", 0), proxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        httpx.post(f"{url}/i/r/v1/chat/completions", json={"model": "m", "messages": [
            {"role": "user", "content": "The release branch is release/next, cut from main "
                                        "every Thursday at 02:00 by the cutter bot on "
                                        "bastion-7."}]})
        httpx.post(f"{url}/i/r/v1/chat/completions", json={"model": "m", "messages": [
            {"role": "user", "content": "Our office plants get watered on Mondays."}]})
        proxy.writes.drain(10)
        reply = httpx.post(f"{url}/i/r/v1/chat/completions", json={"model": "m", "messages": [
            {"role": "user", "content": "Which branch do we release from?"}]})
        request_id = reply.headers["X-AIMemory-Request"]
        proxy.writes.drain(10)
        memory = proxy.identities.memory("r")
        labels = memory.store.db.execute(
            "SELECT m.text, l.value FROM labels l JOIN memories m ON m.id = l.memory_id "
            "WHERE l.request_id=?", (request_id,)).fetchall()
        used = {r["text"][:20]: r["value"] for r in labels}
        assert used.get("The release branch i") == 1.0, used
        # The reply itself is nowhere in the store.
        rows = memory.store.db.execute("SELECT text FROM memories").fetchall()
        assert not any("release bot." == r["text"][-12:] and "It is" in r["text"] for r in rows)
    finally:
        server.shutdown()
        server.server_close()
        proxy.writes.drain(5)
        proxy.writes.stop()
        proxy.close()


def test_memory_routes_mirror_the_library(proxy_url):
    url, proxy = proxy_url()
    httpx.post(f"{url}/i/svc/aimemory/end", json={
        "episode": "e1", "messages": [{"role": "user",
                                       "content": "Backups run at 02:00 to the cold bucket."}]})
    proxy.writes.drain(10)
    begun = httpx.post(f"{url}/i/svc/aimemory/begin", json={
        "episode": "e2", "messages": [{"role": "user", "content": "When do backups run?"}]}).json()
    assert begun["episode"] == "e2" and begun["request_id"]
    assert "02:00" in begun["messages"][-1]["content"]
    assert begun["injected"]
    tool = httpx.post(f"{url}/i/svc/aimemory/tool", json={
        "episode": "e2", "call_id": "x1", "name": "check", "result": "fail",
        "is_error": True}).json()
    assert tool["outcome"] == "failure"
    context = httpx.post(f"{url}/i/svc/aimemory/context",
                         json={"query": "backups schedule"}).json()
    assert context["block"] and "02:00" in context["block"]
    bad = httpx.post(f"{url}/i/svc/aimemory/outcome", json={"episode": "e2", "result": "maybe"})
    assert bad.status_code == 400


def test_identity_keys_gate_each_identity(proxy_url, upstream):
    url, proxy = proxy_url(identity_keys={"k-alice": {"alice"}, "k-admin": {"*"}})
    body = {"model": "m", "messages": [{"role": "user", "content": "hello"}]}
    assert httpx.post(f"{url}/i/alice/v1/chat/completions", json=body,
                      headers={"Authorization": "Bearer k-alice"}).status_code == 200
    assert httpx.post(f"{url}/i/bob/v1/chat/completions", json=body,
                      headers={"Authorization": "Bearer k-alice"}).status_code == 401
    assert httpx.post(f"{url}/i/bob/v1/chat/completions", json=body,
                      headers={"Authorization": "Bearer k-admin"}).status_code == 200
    assert httpx.post(f"{url}/i/bob/v1/chat/completions", json=body).status_code == 401
    # The proxy's key is not relayed to the upstream.
    assert "authorization" not in {k.lower() for k in upstream.requests[-1][2]}


def test_other_routes_pass_through(proxy_url, upstream):
    url, proxy = proxy_url()
    reply = httpx.get(f"{url}/i/x/v1/models")
    assert reply.status_code == 200 and reply.json() == {"data": []}
    assert upstream.requests[-1][1] == "/v1/models"
    health = httpx.get(f"{url}/health").json()
    assert health["status"] == "ok" and health["version"]
