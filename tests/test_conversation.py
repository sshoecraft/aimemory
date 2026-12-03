"""The two-phase turn, tool results, outcomes, procedures, and send()."""

import json

from aimemory import MemorySystem, OutcomeRules


class ScriptedModel:
    """Stands in for the app's model: returns the replies it was given, in order,
    and keeps what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def generate(self, messages, tools=None, **params):
        self.seen.append(messages)
        return self.replies.pop(0)


def tool_call(call_id, name, arguments):
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": call_id, "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def test_begin_injects_and_end_captures_the_user_turn(semantic):
    semantic.remember("The staging database is on host pg-stage-3.", key="db.staging")
    conv = semantic.conversation()
    messages = [{"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Which host is the staging database on? "
                                            "Also note we deploy every Tuesday."}]
    turn = conv.begin(messages)
    assert turn.block is not None
    assert "pg-stage-3" in turn.messages[-1]["content"]
    # The system prompt is untouched; the caller's list is untouched.
    assert turn.messages[0] == messages[0]
    assert "pg-stage-3" not in messages[-1]["content"]

    conv.end(turn, {"role": "assistant", "content": "pg-stage-3. Noted about Tuesdays."})
    texts = [m.text for m in semantic.all()]
    assert any("deploy every Tuesday" in t for t in texts)
    assert not any("Noted about Tuesdays" in t for t in texts)

    # The same transcript sent again captures nothing new.
    conv.end(conv.begin(messages), {"role": "assistant", "content": "again"})
    assert len(semantic.all()) == len(texts)


def test_tool_error_is_a_failure_and_rules_classify_results(db_path, config, embedder):
    rules = OutcomeRules({"run_tests": lambda args, result: "success" if "passed" in result
                          else "failure"})
    memory = MemorySystem.open(db_path, identity="t", embedder=embedder, config=config,
                               background=False, outcome_rules=rules)
    conv = memory.conversation()
    assert conv.tool_result("c1", "permission denied", is_error=True, name="deploy") == "failure"
    assert conv.tool_result("c2", "12 passed", name="run_tests") == "success"
    assert conv.tool_result("c3", "3 failed", name="run_tests") == "failure"
    assert conv.tool_result("c4", "listing", name="ls") is None
    # Idempotent on the call id: resending records nothing new.
    assert conv.tool_result("c1", "permission denied", is_error=True, name="deploy") is None
    outcomes = memory.store.db.execute("SELECT result FROM outcomes ORDER BY id").fetchall()
    assert [r["result"] for r in outcomes] == ["failure", "success", "failure"]
    assert len(memory.events(kind="tool_result")) == 4
    memory.close()


def test_success_stores_the_tool_sequence_as_a_procedure(semantic):
    conv = semantic.conversation()
    turn = conv.begin([{"role": "user", "content": "Rotate the TLS certificate on the "
                                                   "edge proxy for example.org"}])
    conv.end(turn, tool_call("t1", "fetch_cert", {"domain": "example.org"}))
    conv.tool_result("t1", "cert issued")
    conv.end(turn, tool_call("t2", "reload", {"service": "edge-proxy"}))
    conv.tool_result("t2", "reloaded")
    conv.outcome("success", evidence="https check passed")

    procedures = [m for m in semantic.all() if m.kind == "procedure"]
    assert len(procedures) == 1
    text = procedures[0].text
    assert text.startswith("Procedure that succeeded for: Rotate the TLS certificate")
    assert '1. fetch_cert({"domain":"example.org"})' in text
    assert '2. reload({"service":"edge-proxy"})' in text
    assert procedures[0].attribution == "observed"

    # A later, similar request finds it.
    block = semantic.context("how do I rotate the TLS cert on the edge proxy")
    assert block is not None and any(m.kind == "procedure" for m in block.memories)


def test_failure_stores_no_procedure(semantic):
    conv = semantic.conversation()
    turn = conv.begin([{"role": "user", "content": "Migrate the orders table to the new "
                                                   "schema version"}])
    conv.end(turn, tool_call("m1", "migrate", {"table": "orders"}))
    conv.tool_result("m1", "lock timeout", is_error=True)
    assert [m for m in semantic.all() if m.kind == "procedure"] == []


def test_send_runs_tools_until_the_model_answers(semantic):
    semantic.remember("The orders service owner is the payments team.")
    model = ScriptedModel([tool_call("a1", "lookup", {"service": "orders"}),
                           {"role": "assistant", "content": "The payments team owns it."}])
    semantic.backend = model
    ran = []

    def run_tool(name, arguments):
        ran.append((name, arguments))
        return "owner: payments"

    conv = semantic.conversation()
    reply = conv.send([{"role": "user", "content": "Who owns the orders service?"}],
                      run_tool=run_tool)
    assert reply["content"] == "The payments team owns it."
    assert ran == [("lookup", {"service": "orders"})]
    # The model saw the injected memory, then the tool result.
    assert "payments team" in model.seen[0][-1]["content"]
    assert model.seen[1][-1] == {"role": "tool", "tool_call_id": "a1",
                                 "content": "owner: payments"}
    assert len(semantic.events(kind="tool_result")) == 1


def test_background_writes_and_pump_mode(db_path, config, embedder):
    memory = MemorySystem.open(db_path, identity="p", embedder=embedder, config=config,
                               background="pump")
    memory.ingest_async([("user", "The cron jobs run in UTC on the scheduler box.")])
    assert memory.all() == []
    assert memory.pump_writes() == 1
    assert [m.text for m in memory.all()] == ["The cron jobs run in UTC on the scheduler box."]
    memory.close()

    threaded = MemorySystem.open(db_path, identity="q", embedder=embedder, config=config)
    threaded.ingest_async([("user", "Logs are shipped to the loki cluster nightly.")])
    assert threaded.drain(10)
    assert [m.text for m in threaded.all()] == ["Logs are shipped to the loki cluster nightly."]
    threaded.close()
