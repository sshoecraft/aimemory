"""The proxy in front of a real model server. Opt-in:

    AIMEM_LIVE_UPSTREAM=http://localhost:8000 AIMEM_LIVE_MODEL=<model id> pytest tests/test_live_proxy.py

Sends a handful of short requests with thinking off. Point it at a server whose
users will not mind three extra requests.
"""

import os
import threading
import time

import httpx
import pytest

from aimemory import Config
from aimemory.proxy.identity import Identities
from aimemory.proxy.server import Proxy, Server

UPSTREAM = os.environ.get("AIMEM_LIVE_UPSTREAM", "")
MODEL = os.environ.get("AIMEM_LIVE_MODEL", "")

pytestmark = [pytest.mark.live,
              pytest.mark.skipif(not (UPSTREAM and MODEL), reason="AIMEM_LIVE_UPSTREAM unset")]


def ask(url, identity, messages):
    return httpx.post(f"{url}/i/{identity}/v1/chat/completions", timeout=300, json={
        "model": MODEL, "messages": messages, "max_tokens": 120, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}})


def test_memory_reaches_a_real_model_and_an_outcome_is_credited(tmp_path, embedder):
    config = Config()
    config.use_extractor = False
    config.explore = 0.0
    identities = Identities(str(tmp_path / "mem"), config, embedder=embedder)
    identities.start_writes()
    proxy = Proxy(identities, config, upstream=UPSTREAM)
    server = Server(("127.0.0.1", 0), proxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        first = ask(url, "live", [{"role": "user", "content":
                    "Remember this for later: our release train leaves every Thursday at "
                    "15:00 from the branch called release/next. Just say OK."}])
        assert first.status_code == 200, first.text
        proxy.writes.drain(30)

        second = ask(url, "live", [{"role": "user", "content":
                     "Which branch does our release train leave from, and when? "
                     "Answer in one sentence."}])
        assert second.status_code == 200, second.text
        sent = proxy.last_forwarded["messages"][-1]["content"]
        assert "release/next" in sent, sent
        answer = second.json()["choices"][0]["message"]["content"]
        assert "release/next" in answer, answer

        episode = second.headers["X-AIMemory-Episode"]
        reported = httpx.post(f"{url}/i/live/aimemory/outcome",
                              json={"episode": episode, "result": "success",
                                    "evidence": "answer named the branch"})
        assert reported.json()["ok"]
        proxy.writes.drain(30)
        stats = httpx.get(f"{url}/i/live/aimemory/stats").json()
        assert stats["outcomes"] == 1 and stats["learning"]["stage"] in ("similarity",
                                                                          "reranker")
    finally:
        server.shutdown()
        server.server_close()
        proxy.writes.drain(10)
        proxy.writes.stop()
        proxy.close()
