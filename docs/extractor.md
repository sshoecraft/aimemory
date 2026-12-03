# The extractor

The one optional model aimemory may run: at most one per system, shared by
every app and process on the host. It decides which sentences of a user's
message are worth keeping, and labels each from a fixed set:

    fact  preference  decision  procedure

It never writes text. Every backend answers with sentence slot numbers and
labels; the library stores the user's own words for the slots kept. The worst
an extractor can do is keep the wrong verbatim sentence or miss one -- never
store a fabricated fact.

Without an extractor everything works: every user turn is chunked and stored,
and the learned scorer filters at read time. With one, the store holds less
noise and preferences are pinned.

## One model per system

- **The library cannot load a model.** It contains no model-loading code path;
  it talks to the daemon over a Unix socket with a stdlib client.
- **One daemon.** An exclusive `flock` on `extractor.lock`, held for the life of
  the process. A second daemon exits immediately. The kernel releases the lock
  when the process dies (crash and `kill -9` included), so a stale lock never
  blocks a restart, and the socket is only re-bound while holding it.
- **One queue.** Every connection's requests go through one FIFO worker. A
  llama.cpp context is not thread-safe, and extraction is background work.

The daemon never downloads anything; `pip install` never downloads a model.

## Modes

| Mode | Socket | Who sets it up | Guarantee |
|---|---|---|---|
| user (default) | `$XDG_RUNTIME_DIR/aimemory/` (or a private 0700 dir checked to be ours), mode 0600 | any user | one model per user, private |
| shared | a path named in the config, group access (0660) | one user, explicitly | one model for the users who opt in |
| system | `/run/aimemory/` (`/var/run/aimemory/` on macOS) | an admin, once | one model per system |

The daemon sees raw messages, so sharing is never implicit. Both sides check
the kernel's peer credentials: the daemon serves its own uid, root, listed
`allow_uids` and (shared/system) members of the socket's group; a client trusts
a daemon running as itself, one in an admin-controlled directory, or a uid in
`AIMEM_EXTRACTOR_TRUST_UIDS`. A socket path in a world-writable directory
proves nothing about who is listening on it.

A daemon whose backend sends text off the machine (`remote: true` in its
hello) is refused by clients unless `AIMEM_ALLOW_REMOTE_EXTRACTOR=1`.

## Configuration

`$XDG_CONFIG_HOME/aimemory/extractor.toml` (default `~/.config/...`), over
`/etc/aimemory/extractor.toml`, under `AIMEM_EXTRACTOR_*` environment
variables. The default backend is `none`.

```toml
backend = "gguf"            # "none" | "openai" | "gguf" | "mlx"
device  = "auto"            # "auto" | "cpu" | "gpu"
mode    = "user"            # "user" | "system" | "shared"

[gguf]
model = "~/.cache/aimemory/models/owner--extractor/<rev>/extractor.Q8_0.gguf"
gpu_min_free_mb = 6000      # below this much FREE GPU memory, run on CPU

[openai]                    # a remote or other-host model
base_url    = "http://other-host:8000/v1"
model       = "big-model"
api_key_env = "OPENAI_API_KEY"

[fetch]
repo     = "owner/aimemory-extractor"
revision = "<commit>"
files    = { "extractor.Q8_0.gguf" = "<sha256>", "aimemory_labels.json" = "<sha256>" }
```

An API key written into the file is accepted only when the file is readable by
its owner alone; `api_key_env` names a variable instead.

## Backends

- **openai**: any OpenAI-compatible server, asked the labelling prompt with a
  JSON schema (falling back to plain JSON when the server lacks structured
  output). Only slot numbers and labels are read from the answer. Point it at a
  server other than the one your apps use: extra requests evict their cache.
- **gguf** (llama.cpp, `pip install 'aimemory[gguf]'`): a fine-tuned extractor
  -- one shipped with `aimemory_labels.json` -- is read straight off its logits,
  one label token per slot, argmax over the label ids alone. Any other GGUF is
  asked the prompt under a grammar that only admits valid slot numbers and
  labels. llama-cpp-python is an extra because PyPI ships it as source and
  installing it compiles llama.cpp.
- **mlx** (Apple Silicon, `pip install 'aimemory[mlx]'`): the same two modes.

A plain `pip install aimemory` includes no local model runtime, so out of the
box only `none` and `openai` can run. Choosing `gguf` or `mlx` is choosing to
run a model, and it means installing that extra; the daemon says which one
when it is missing.

**Device.** MLX on Apple Silicon; otherwise a CUDA GPU only if it has
`gpu_min_free_mb` *free* (read from nvidia-smi -- a box serving another model
can have every card nearly full); otherwise the CPU. The choice is reported in
the daemon's hello, never assumed: llama-cpp-python's default is no offload and
it warns about nothing.

## The fine-tuned model's frame

```
[BOS] <S0> sentence 0 tokens <S1> sentence 1 tokens ... <ANSWER>  ->  L0 L1 ... L(n-1)
```

Marker and label tokens are carved from the base tokenizer's reserved
`<unusedN>` tokens (no embedding resize, the stock GGUF conversion path). The
ids are decided at training time and shipped as `aimemory_labels.json`; the
daemon reads them from there. One frame builder (`frame.build`) produces both
training rows and live frames, and one splitter (`aimemory.text.sentences`)
defines the slots everywhere. The label set is versioned
(`protocol.LABELS_VERSION`); a model trained for another version is refused at
load.

## Protocol

Newline-delimited JSON over the Unix socket: `hello` (protocol and label-set
versions, backend, device, whether text leaves the machine), `extract` (text
in, `[[start, end, label], ...]` out, character offsets into the text sent),
`status`. Spans are validated before the library slices anything with them. Any
failure returns `None` to capture, which then stores plain chunks; the client
backs off for a minute before trying the daemon again.

## Training

```bash
aimemory-extractor label    --jsonl messages.jsonl --db '~/.aimemory/*.db' \
                            --base-url http://big-host:8000 --model BIG -o labels.jsonl
aimemory-extractor dataset  --labels labels.jsonl --base-model google/gemma-... -o data/
aimemory-extractor train    --data data/ --base-model google/gemma-... -o model/
aimemory-extractor evaluate --data data/ --model model/
aimemory-extractor convert  --model model/ --llama-cpp ~/src/llama.cpp -o release/ [--mlx]
```

- `label` is the only step that calls a large model: a deliberate, offline run.
  It reads user turns from aimemory databases' event logs and/or JSONL.
- `dataset` drops identical text with different teacher labels (a
  contradiction in the data) and prints one decoded row -- structural checks
  cannot see a field that is legally empty.
- `train` left-pads rows so answers end at the sequence end, asks the model for
  only the last few positions' logits (`logits_to_keep`; with a 262,144-entry
  vocabulary full logits are gigabytes per batch), and computes cross-entropy
  over the five label logits at the answer positions -- the same restricted
  argmax the daemon decodes with. Held-out agreement is measured per epoch and
  the best epoch is kept.
- `convert` strips tokenizer entries with no embedding row and supplies
  `tokenizer.model` (both needed for Gemma checkpoints to pass llama.cpp's
  converter), writes Q8_0, and a `manifest.json` of sha256s -- the `[fetch]`
  block users paste. Conversion can cost agreement; measure each artifact
  (`tests/test_gguf_extractor.py` compares a GGUF's answers with its
  checkpoint's).
