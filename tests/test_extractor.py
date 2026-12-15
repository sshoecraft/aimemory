"""The extractor: config, device choice, the labelling contract, the daemon's
one-instance lock and socket, the client and its fallback, fetch."""

import hashlib
import json
import os
import threading
import time
import types

import pytest

from aimemory import Config, MemorySystem
from aimemory.extractor import config as configuration
from aimemory.extractor import device, labelling, protocol
from aimemory.extractor.backends import OpenAIBackend
from aimemory.extractor.client import ExtractorClient
from aimemory.extractor.daemon import AlreadyRunning, Daemon
from aimemory.extractor.fetch import FetchError, fetch


# -- config --------------------------------------------------------------------

def write(path, text, mode=0o600):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        handle.write(text)
    os.chmod(path, mode)
    return path


def test_default_backend_is_none(tmp_path):
    config = configuration.load(files=[], environ={})
    assert config["backend"] == "none" and config["mode"] == "user"


def test_toml_layers_and_env_override(tmp_path):
    system = write(str(tmp_path / "etc.toml"), 'backend = "openai"\n[openai]\n'
                   'base_url = "http://a:1/v1"\nmodel = "big"\n')
    user = write(str(tmp_path / "user.toml"), '[openai]\nmodel = "bigger"\n')
    config = configuration.load(files=[system, user],
                                environ={"AIMEM_EXTRACTOR_DEVICE": "cpu"})
    assert config["openai"]["base_url"] == "http://a:1/v1"
    assert config["openai"]["model"] == "bigger"
    assert config["device"] == "cpu"
    assert config["sources"] == [system, user]


def test_invalid_config_is_refused(tmp_path):
    bad = write(str(tmp_path / "bad.toml"), 'backend = "gguf"\n')
    with pytest.raises(configuration.ConfigError, match="model"):
        configuration.load(files=[bad], environ={})
    shared = write(str(tmp_path / "shared.toml"), 'mode = "shared"\n')
    with pytest.raises(configuration.ConfigError, match="socket"):
        configuration.load(files=[shared], environ={})


def test_a_key_in_a_readable_file_is_refused(tmp_path):
    text = ('backend = "openai"\n[openai]\nbase_url = "http://a/v1"\nmodel = "m"\n'
            'api_key = "secret"\n')
    loose = write(str(tmp_path / "loose.toml"), text, mode=0o644)
    with pytest.raises(configuration.ConfigError, match="readable by others"):
        configuration.load(files=[loose], environ={})
    tight = write(str(tmp_path / "tight.toml"), text, mode=0o600)
    assert configuration.api_key(configuration.load(files=[tight], environ={})) == "secret"


# -- device ----------------------------------------------------------------------

def test_device_choice_reads_free_memory_not_presence(monkeypatch):
    # The CUDA path: on Apple Silicon a GPU build goes to Metal before free
    # memory is read at all.
    monkeypatch.setattr(device, "apple_silicon", lambda: False)
    full = device.choose("gguf", free=[(0, 1500), (1, 1700)], supports_gpu=True,
                         gpu_min_free_mb=6000)
    assert full.device == "cpu" and "1700 MB free" in full.reason
    roomy = device.choose("gguf", free=[(0, 1500), (1, 20000)], supports_gpu=True)
    assert roomy.device == "cuda:1" and roomy.n_gpu_layers == -1 and roomy.main_gpu == 1
    assert device.choose("gguf", free=[(0, 20000)], supports_gpu=False).device == "cpu"
    assert device.choose("gguf", preference="cpu", free=[(0, 20000)],
                         supports_gpu=True).device == "cpu"
    with pytest.raises(RuntimeError, match="below gpu_min_free_mb"):
        device.choose("gguf", preference="gpu", free=[(0, 100)], supports_gpu=True)


# -- the labelling contract ----------------------------------------------------------

def test_parse_answer_keeps_only_valid_slots_and_labels():
    answer = ('Sure! {"keep": [{"slot": 0, "label": "fact"}, {"slot": 9, "label": "fact"},'
              ' {"slot": 1, "label": "opinion"}, {"slot": 2, "label": "preference"},'
              ' {"slot": true, "label": "fact"}]}')
    assert labelling.parse_answer(answer, 3) == {0: "fact", 2: "preference"}
    assert labelling.parse_answer("no json here", 3) == {}


def test_adjacent_kept_slots_merge_into_one_span():
    text = "I use Helix. It is my main editor. The build is red."
    window = labelling.slots(text)[0]
    spans = labelling.to_spans(text, window, {0: "preference", 1: "preference"})
    assert [(text[s:e], label) for s, e, label in spans] == [
        ("I use Helix. It is my main editor.", "preference")]


def test_grammar_lists_only_valid_slots():
    grammar = labelling.gbnf(3)
    assert 'slot ::= "0" | "1" | "2"' in grammar
    for label in protocol.LABELS:
        assert label in grammar


def test_validate_spans_refuses_out_of_range():
    assert protocol.validate_spans([[0, 4, "fact"]], 10) == [(0, 4, "fact")]
    for bad in ([[0, 11, "fact"]], [[3, 3, "fact"]], [[0, 4, "nope"]], [["a", 4, "fact"]]):
        with pytest.raises(protocol.ProtocolError):
            protocol.validate_spans(bad, 10)


# -- daemon and client -----------------------------------------------------------------

@pytest.fixture
def teacher_server(json_server):
    """A scripted OpenAI-compatible server: keeps every sentence that mentions
    'prefer' as a preference and every one that mentions 'deploy' as a fact."""

    def handler(method, path, headers, raw):
        body = json.loads(raw)
        lines = body["messages"][-1]["content"].splitlines()
        keep = []
        for line in lines:
            slot = int(line[1:line.index("]")])
            if "prefer" in line:
                keep.append({"slot": slot, "label": "preference"})
            elif "deploy" in line:
                keep.append({"slot": slot, "label": "fact"})
        reply = {"choices": [{"message": {"role": "assistant",
                                          "content": json.dumps({"keep": keep})}}]}
        return 200, {"Content-Type": "application/json"}, json.dumps(reply).encode()

    return json_server(handler)


@pytest.fixture
def daemon(runtime_dir, teacher_server):
    config = configuration.load(files=[], environ={})
    config["backend"] = "openai"
    config["openai"] = dict(config["openai"], base_url=teacher_server.url, model="teacher")
    backend = OpenAIBackend(config["openai"])
    running = Daemon(config, backend=backend, log=lambda m: None)
    running.start()
    thread = threading.Thread(target=running.serve_forever, daemon=True)
    thread.start()
    yield running
    running.running = False
    try:
        running.server.close()
    except Exception:
        pass
    thread.join(timeout=5)


def library_config(socket_path):
    config = Config()
    config.extractor_socket = socket_path
    config.explore = 0.0
    return config


def test_one_daemon_per_lock(daemon):
    second = Daemon(daemon.config, backend=daemon.backend, log=lambda m: None)
    with pytest.raises(AlreadyRunning):
        second.start()
    assert oct(os.stat(daemon.socket_path).st_mode & 0o777) == "0o600"


def test_client_round_trip_and_hello(daemon):
    client = ExtractorClient.discover(library_config(daemon.socket_path))
    text = "Hi there. I prefer tabs over spaces. We deploy from the release branch. Thanks!"
    spans = client.extract(text)
    assert [(text[s:e], label) for s, e, label in spans] == [
        ("I prefer tabs over spaces.", "preference"),
        ("We deploy from the release branch.", "fact")]
    described = client.describe()
    assert described["backend"] == "openai" and described["extracted"] == 1
    status = client.status()
    assert status["extracted"] == 1 and status["slots"] == 4 and status["kept"] == 2


def test_capture_uses_the_extractor_and_pins_preferences(daemon, tmp_path):
    memory = MemorySystem.open(str(tmp_path / "m.db"), identity="x", with_embedder=False,
                               config=library_config(daemon.socket_path), background=False)
    captured = memory.ingest([("user", "Morning! I prefer short answers without preamble. "
                                       "Can you look at this stack trace?")])
    assert captured.method == "extractor"
    rows = memory.all()
    assert [(m.text, m.kind) for m in rows] == [
        ("I prefer short answers without preamble.", "preference")]
    assert [m.text for m in memory.pinned()] == ["I prefer short answers without preamble."]
    # The whole turn is still in the event log, so nothing is lost.
    assert "stack trace" in json.loads(memory.events(kind="user_turn")[0]["data"])["text"]
    memory.close()


def test_client_refuses_a_remote_backend_unless_allowed(daemon):
    daemon.backend.remote = True
    client = ExtractorClient.discover(library_config(daemon.socket_path))
    assert client.extract("I prefer tea.") is None
    assert "off this machine" in client.refused
    allowed = library_config(daemon.socket_path)
    allowed.allow_remote_extractor = True
    assert ExtractorClient.discover(allowed).extract("I prefer tea.") == [(0, 13, "preference")]


def test_capture_falls_back_to_chunks_when_the_daemon_goes_away(daemon, tmp_path):
    memory = MemorySystem.open(str(tmp_path / "m.db"), identity="x", with_embedder=False,
                               config=library_config(daemon.socket_path), background=False)
    assert memory.ingest([("user", "We deploy on Fridays at noon.")]).method == "extractor"
    daemon.running = False
    daemon.server.close()
    time.sleep(0.2)
    daemon.stop()
    memory.extractor.drop()
    captured = memory.ingest([("user", "The on-call phone is in the second drawer.")])
    assert captured.method == "chunks"
    assert "The on-call phone is in the second drawer." in [m.text for m in memory.all()]
    memory.close()


def test_rederive_with_an_extractor_replaces_plain_chunks(daemon, tmp_path):
    config = library_config(daemon.socket_path)
    config.use_extractor = False
    memory = MemorySystem.open(str(tmp_path / "m.db"), identity="x", with_embedder=False,
                               config=config, background=False)
    memory.ingest([("user", "Hello again. I prefer dark mode in every tool.")])
    assert [m.kind for m in memory.all()] == ["utterance"]
    memory.extractor = ExtractorClient.discover(library_config(daemon.socket_path))
    memory.extractor_checked = True
    memory.rederive()
    assert [(m.text, m.kind) for m in memory.all()] == [
        ("I prefer dark mode in every tool.", "preference")]
    memory.close()


# -- fetch ---------------------------------------------------------------------------

def test_fetch_verifies_sha256(json_server, tmp_path):
    payload = b"pretend these are model weights" * 1000
    digest = hashlib.sha256(payload).hexdigest()
    server = json_server(lambda method, path, headers, raw: (200, {}, payload))
    directory = fetch("owner/model", "abc123", {"extractor.Q8_0.gguf": digest},
                      root=str(tmp_path), token="", base=server.url, log=lambda m: None)
    with open(os.path.join(directory, "extractor.Q8_0.gguf"), "rb") as handle:
        assert handle.read() == payload
    assert server.requests[-1][1] == "/owner/model/resolve/abc123/extractor.Q8_0.gguf"

    with pytest.raises(FetchError, match="does not match"):
        fetch("owner/model", "abc124", {"extractor.Q8_0.gguf": "0" * 64},
              root=str(tmp_path), token="", base=server.url, log=lambda m: None)
    leftovers = os.listdir(os.path.join(str(tmp_path), "owner--model", "abc124"))
    assert leftovers == []


# -- hardening -------------------------------------------------------------------

def raw_exchange(socket_path, payload):
    import socket as socketlib
    sock = socketlib.socket(socketlib.AF_UNIX, socketlib.SOCK_STREAM)
    sock.settimeout(5)
    sock.connect(socket_path)
    sock.sendall(payload)
    line = sock.makefile("rb").readline()
    sock.close()
    return json.loads(line) if line else None


def test_a_malformed_line_gets_an_error_reply(daemon):
    reply = raw_exchange(daemon.socket_path, b"this is not json\n")
    assert reply["ok"] is False and "malformed" in reply["error"]


def test_a_hello_with_a_bad_protocol_value_gets_an_error_reply(daemon):
    reply = raw_exchange(daemon.socket_path, b'{"op": "hello", "protocol": "seven"}\n')
    assert reply["ok"] is False and "not supported" in reply["error"]
    # The daemon is still serving.
    reply = raw_exchange(daemon.socket_path,
                         protocol.encode({"op": "hello", "protocol": protocol.PROTOCOL}))
    assert reply["ok"] is True


def test_the_lock_is_never_taken_through_a_symlink(tmp_path):
    from aimemory.extractor.daemon import acquire_lock
    target = tmp_path / "precious"
    target.write_text("keep me")
    link = tmp_path / "extractor.lock"
    link.symlink_to(target)
    with pytest.raises(OSError):
        acquire_lock(str(link))
    assert target.read_text() == "keep me"


def test_training_trains_the_label_token_rows():
    from aimemory.extractor.frame import LabelMap
    from aimemory.extractor.train.finetune import label_token_ids
    labelmap = LabelMap.carve(list(range(1000, 1100)))
    ids = label_token_ids(labelmap)
    assert set(labelmap.output_ids) <= set(ids) and set(labelmap.slot_ids) <= set(ids)
    assert labelmap.answer_id in ids and len(ids) == len(set(ids))


def test_the_base_config_is_restored_after_saving(tmp_path):
    from aimemory.extractor.train.finetune import restore_base_config
    base, out = tmp_path / "base", tmp_path / "out"
    base.mkdir()
    out.mkdir()
    (base / "config.json").write_text('{"global_head_dim": 512}')
    (out / "config.json").write_text('{"per_layer_config": {}}')
    restore_base_config(str(base), str(out), log=lambda m: None)
    assert json.loads((out / "config.json").read_text()) == {"global_head_dim": 512}


def test_a_held_back_hub_says_to_train_elsewhere(monkeypatch):
    import builtins

    from aimemory.extractor.train import finetune
    real_import = builtins.__import__

    def refusing(name, *args, **kwargs):
        if name == "torch":
            # Imported first: without a stand-in, an environment with no torch
            # fails there and never reaches transformers' hub check.
            return types.ModuleType("torch")
        if name == "transformers":
            raise ImportError("huggingface-hub>=2.4.0,<3.0 is required for a normal "
                              "functioning of this module, but found huggingface-hub==1.33.0.")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refusing)
    with pytest.raises(SystemExit) as raised:
        finetune.training_stack()
    assert "separate environment" in str(raised.value)
