# aimemory

Memory for agent and assistant projects: the user's own words, kept verbatim,
searched and injected into the requests they bear on.

aimemory sits between an application and the model it uses. On the way in it
adds the memories that bear on the request; on the way out it records what the
user said and what the tools did, and reads the model's reply for which of the
injected memories it actually used. Those labels train a small reranker
aimemory owns, which decides which of the candidates retrieval found make the
block -- and serves only once it beats plain similarity order on requests it
was not trained on.

What that buys, measured ([docs/bench.md](docs/bench.md)):

- **Answers.** A 31B model asked about LoCoMo conversations it has no other
  access to: token F1 0.7 with no memory, 38.3 with aimemory's block, 54.1
  with exactly the evidence. Nearly all that is lost to the ceiling is
  retrieval missing the evidence, for a third of questions.
- **The reranker** puts 7-9 points more of the needed evidence into the block
  than similarity order, on held-out questions.
- **What it learns is a ranking, not your history.** A reranker trained on
  other conversations did as well as one trained on the conversation's own
  traffic, and the per-memory record of past use cost about a point. The
  learning numbers come from simulated labels; the detector that reads real
  replies held up on one model (precision 0.70, against 0.76 on the
  simulation's).

It never sends a request of its own to your model, never stores the model's
replies, and never changes the model's weights.

```python
from aimemory import MemorySystem

memory = MemorySystem.open("./memory.db", identity="bot-1")
conv = memory.conversation()

turn = conv.begin(messages)          # memory injected into turn.messages
reply = my_model(turn.messages)      # your model call, unchanged
conv.end(turn, reply)                # the user's turn is captured, verbatim;
                                     # the reply is read for what it used
conv.tool_result(call_id, output, is_error=False)
conv.outcome("success")              # recorded; a success stores the procedure
```

## What it refuses to do

- **Store generated text.** The model's replies are read for labels and
  discarded; they never become memories. Memories are the user's own words
  and what your code writes; a tool result becomes one only when your code
  writes it. Two exceptions, both marked in the block as not the user's: text
  an agent writes deliberately through the MCP server's `memory_write` tool
  (attributed `agent`), and procedures (attributed `observed`), which keep the
  tool calls that ran in an episode whose success code verified.
- **Interpret on the write path.** Stored text is a slice of what the user
  typed. Small models produce junk at that step, and nothing can check a large
  model's paraphrase.
- **Let a model assert confidence, success or usefulness.** Code decides all
  three. Usefulness is learned separately from truth.
- **Drop memories by learning.** The reranker only reorders what retrieval
  found; with no model that has passed its check, the order is similarity
  order. It cannot keep an unrelated question's block empty: more than half
  of off-topic questions still get memories. Which relevance memories go in
  is the fixed relevance floor's decision; preferences (`kind="preference"`)
  are pinned and go in every block whatever the floor says.
- **Put a generative model on the read path.** Retrieval plus the reranker is
  a few SQLite queries and one small dot product per candidate.

## Three ways in

| | For |
|---|---|
| the library | Python apps, including ones running a local GGUF with no server |
| `aimemory-proxy` | unmodified OpenAI/Anthropic clients: change the base URL to `http://host:8080/i/<identity>/v1` |
| the proxy's memory routes | apps in other languages, and many instances sharing one memory: `POST /i/<identity>/aimemory/begin` / `end` / `tool` / `outcome` |

The proxy returns an `X-AIMemory-Episode` header, so an app that never imports
aimemory can still report an outcome later.

## Install

```bash
pip install git+https://github.com/sshoecraft/aimemory
pip install 'aimemory[gguf] @ git+https://github.com/sshoecraft/aimemory'    # + llama.cpp extractor backend
pip install 'aimemory[mlx] @ git+https://github.com/sshoecraft/aimemory'     # + MLX extractor backend (Apple Silicon)
pip install 'aimemory[train] @ git+https://github.com/sshoecraft/aimemory'   # + extractor training
```

Python 3.11+. One install gives the library, the proxy, the MCP server and the
extractor daemon. `numpy`, `httpx`, `fastembed` and `threadpoolctl` (which
keeps the read path's matrix products to a few BLAS threads) come with it (the default
retrieval is hybrid, and without an embedder it silently falls back to lexical
matching). No local model runtime does: an extractor that runs a model locally
is something you configure, and its runtime is the `[gguf]` or `[mlx]` extra
(`llama-cpp-python` compiles llama.cpp on install). Out of the box the
extractor can only use `none` or a remote `openai` backend. Nothing downloads a
language model at install time.

## The extractor (optional)

At most one local model per system, shared by every app on the host, that
decides which sentences of a user's message are worth keeping. It answers with
sentence slots and labels, never text. Without it every user turn is stored
in chunks, and retrieval and the reranker choose at read time.

```bash
aimemory-extractor config     # what it would run, from ~/.config/aimemory/extractor.toml
aimemory-extractor fetch      # download the configured model, sha256-checked
aimemory-extractor serve      # one per system: flock + Unix socket
```

Backends: a fine-tuned GGUF read off its logits, any GGUF under a grammar, MLX
on Apple Silicon, or a remote OpenAI-compatible model. CPU when there is no GPU
with enough free memory. The training pipeline (teacher labels from a large
model, fine-tune, GGUF/MLX conversion) ships in the same command. See
[docs/extractor.md](docs/extractor.md).

## Docs

- [docs/architecture.md](docs/architecture.md) -- capture, the learning loop, the reranker, the read path, and why
- [docs/bench.md](docs/bench.md) -- the benchmarks, their gates, and what the measurements decided
- [docs/proxy.md](docs/proxy.md) -- identity, episodes, tool results, memory routes
- [docs/extractor.md](docs/extractor.md) -- one model per system, backends, training
- [docs/interface.md](docs/interface.md) -- the supported API
- [docs/embedding.md](docs/embedding.md) -- building it into an app that writes its own prompts: what to write, what to search with, outcomes, identities

## Testing

```bash
pip install -e '.[test]'
python3 -m pytest                       # no GPU, no model server; the first run
                                        # downloads the embedding model
python3 tools/harness.py                # retrieval scenarios
python3 tools/harness.py --measure      # the cosines the relevance floor must separate
```

`tests/test_gguf_extractor.py` and `tests/test_live_proxy.py` run only when
pointed at a model (see their docstrings).

## Status

Pre-release. No fine-tuned extractor model is published yet; the training
pipeline has been run end to end on a small corpus to prove the mechanics. The
MLX backend has not yet been run on Apple Silicon. The learning loop's gains
are measured only with simulated labels on LoCoMo, and its label detector
checked against one real model; nothing has measured it on real traffic. See
[CHANGELOG.md](CHANGELOG.md).

## License

MIT. See [LICENSE](LICENSE).
