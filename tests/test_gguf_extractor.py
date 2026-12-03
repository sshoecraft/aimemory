"""A trained extractor GGUF through the real llama.cpp backend.

Needs a model, so it runs only when pointed at one:

    AIMEM_TEST_GGUF=release/extractor.Q8_0.gguf   the converted model (+ aimemory_labels.json)
    AIMEM_TEST_HF=model/                          optional: the HF checkpoint it came from
    AIMEM_TEST_DATA=data/                         optional: rows built by `dataset`

Checks that matter for a token-output model: the GGUF's tokenizer produces the
same ids as the HF tokenizer the rows were built with (otherwise the model is
served a representation it was never trained on), the daemon answers with
valid spans, and the GGUF's per-slot answers agree with the checkpoint's.
"""

import json
import os
import threading

import pytest

pytest.importorskip("llama_cpp")

GGUF = os.environ.get("AIMEM_TEST_GGUF", "")
HF = os.environ.get("AIMEM_TEST_HF", "")
DATA = os.environ.get("AIMEM_TEST_DATA", "")

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not (GGUF and os.path.isfile(GGUF)),
                                 reason="AIMEM_TEST_GGUF not set to a model file")]

SAMPLES = [
    "I prefer answers in bullet points, no long intros please.",
    "We deploy every Tuesday after the change-review meeting. Today the pipeline is stuck.",
    "What's the difference between a mutex and a semaphore?",
]


@pytest.fixture(scope="module")
def backend():
    from aimemory.extractor import device
    from aimemory.extractor.backends import GGUFBackend

    placement = device.choose("gguf", preference="cpu")
    built = GGUFBackend({"model": GGUF, "n_ctx": 2048}, placement)
    assert built.mode == "classifier"
    yield built
    built.close()


def test_tokenizer_parity_with_the_training_tokenizer(backend):
    if not HF:
        pytest.skip("AIMEM_TEST_HF not set")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(HF)
    for text in SAMPLES:
        assert backend.tokenize(" " + text) == tokenizer.encode(" " + text,
                                                                add_special_tokens=False)


def test_every_slot_gets_exactly_one_label(backend):
    from aimemory.extractor import labelling
    from aimemory.extractor.protocol import LABELS

    for text in SAMPLES:
        window = labelling.slots(text)[0]
        kept = backend.label(text, window)
        assert set(kept) <= set(range(len(window)))
        assert set(kept.values()) <= set(LABELS)


def test_gguf_agrees_with_the_checkpoint(backend):
    if not (HF and DATA):
        pytest.skip("AIMEM_TEST_HF / AIMEM_TEST_DATA not set")
    import torch
    from transformers import AutoModelForCausalLM

    from aimemory.extractor.frame import LabelMap
    from aimemory.extractor.train.finetune import answer_logits, collate

    labelmap = LabelMap.load(HF)
    model = AutoModelForCausalLM.from_pretrained(HF).eval()
    rows = [json.loads(line) for line in open(os.path.join(DATA, "val.jsonl"))]
    rows += [json.loads(line) for line in open(os.path.join(DATA, "train.jsonl"))][:20]
    allowed = torch.tensor(labelmap.output_ids)
    import numpy as np

    from aimemory.extractor.backends import last_logits

    same = total = 0
    for row in rows:
        ids, mask, positions, lengths = collate([row], 0, torch)
        with torch.no_grad():
            hf = answer_logits(model, ids, mask, positions, lengths, allowed, torch)[0]
        hf_pick = [labelmap.output_ids[i] for i in hf.argmax(-1).tolist()]
        # Teacher-forced through the GGUF: same prompt, same answer prefix.
        backend.llm.reset()
        backend.llm.eval(row["input_ids"])
        gguf_pick = []
        for target in row["answer_ids"]:
            logits = last_logits(backend.llm)
            gguf_pick.append(int(np.asarray(labelmap.output_ids)[
                int(np.argmax(logits[labelmap.output_ids]))]))
            backend.llm.eval([target])
        same += sum(int(a == b) for a, b in zip(hf_pick, gguf_pick))
        total += len(hf_pick)
    assert total and same / total >= 0.95, f"GGUF agrees with the checkpoint on {same}/{total}"


def test_daemon_serves_the_gguf(tmp_path, monkeypatch):
    import tempfile

    from aimemory import Config
    from aimemory.extractor import config as configuration
    from aimemory.extractor.client import ExtractorClient
    from aimemory.extractor.daemon import Daemon

    runtime = tempfile.mkdtemp(prefix="aim-")
    os.chmod(runtime, 0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", runtime)
    config = configuration.load(files=[], environ={})
    config["backend"] = "gguf"
    config["device"] = "cpu"
    config["gguf"] = dict(config["gguf"], model=GGUF, n_ctx=2048)
    daemon = Daemon(config, log=lambda m: None)
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    try:
        library = Config()
        library.extractor_socket = daemon.socket_path
        client = ExtractorClient.discover(library)
        for text in SAMPLES:
            spans = client.extract(text)
            assert spans is not None, client.refused
            for start, end, label in spans:
                assert 0 <= start < end <= len(text)
        hello = client.describe()
        assert hello["backend"] == "gguf" and hello["device"] == "cpu"
    finally:
        daemon.running = False
        daemon.server.close()
        thread.join(timeout=5)
