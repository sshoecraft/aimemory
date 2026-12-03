import json

from aimemory.mcp import Server


def call(server, name, arguments, request_id=1):
    reply = server.dispatch({"id": request_id, "method": "tools/call",
                             "params": {"name": name, "arguments": arguments}})
    return json.loads(reply["result"]["content"][0]["text"])


def test_mcp_writes_are_the_agents_and_render_as_such(db_path):
    server = Server(db_path, "u", with_embedder=False)
    assert "memory_recall" in [t["name"] for t in
                               server.dispatch({"id": 1, "method": "tools/list"})
                               ["result"]["tools"]]
    call(server, "memory_write", {"text": "the agent thinks the cache is cold"})
    assert server.store.all_live("u")[0].attribution == "agent"
    recalled = call(server, "memory_recall", {"query": "cache cold"})
    assert recalled["block"].endswith("(agent)")


def test_mcp_recall_ignores_the_old_suspect_flag(db_path):
    server = Server(db_path, "u", with_embedder=False)
    call(server, "memory_write", {"text": "the deploy key lives in the vault"})
    memory_id = server.store.all_live("u")[0].id
    server.store.db.execute("UPDATE memories SET suspect=1 WHERE id=?", (memory_id,))
    server.store.db.commit()
    assert call(server, "memory_recall", {"query": "deploy key vault"})["shown"] == 1
