"""Extractor backends. Each answers one question -- which slots to keep, with
which label -- and none of them ever returns text to be stored.

    openai   a remote OpenAI-compatible model, asked with the labelling prompt
    gguf     llama.cpp. A fine-tuned extractor (shipped with
             aimemory_labels.json) is read off its logits: one label token per
             slot. Any other GGUF is asked the prompt under a grammar that only
             admits valid slot numbers and labels.
    mlx      the same two modes on Apple Silicon.

Heavy imports (llama_cpp, mlx) happen inside the constructors, in the daemon
process only.
"""

import os
import threading

import numpy as np

from . import frame as framing
from . import labelling


class Backend:
    name = "backend"
    remote = False
    endpoint = None
    mode = "generative"

    def label(self, text, window):
        """{slot index: label} for one window of sentence spans."""
        raise NotImplementedError

    def describe(self):
        return {"backend": self.name, "remote": self.remote, "mode": self.mode,
                "endpoint": self.endpoint}

    def close(self):
        pass


class OpenAIBackend(Backend):
    name = "openai"
    remote = True

    def __init__(self, section, key=""):
        import httpx

        base = section["base_url"].rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        self.endpoint = base
        self.model = section["model"]
        self.extra = dict(section.get("extra") or {})
        self.structured = section.get("structured", True)
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.client = httpx.Client(timeout=float(section.get("timeout", 120.0)),
                                   headers=headers)
        # A loopback endpoint keeps text on this machine.
        host = base.split("://", 1)[-1].split("/", 1)[0].split(":")[0].lower()
        self.remote = host not in ("localhost", "127.0.0.1", "::1")

    def label(self, text, window):
        if not window:
            return {}
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 64 + 24 * len(window),
            "messages": [{"role": "system", "content": labelling.SYSTEM},
                         {"role": "user", "content": labelling.render_user(text, window)}],
        }
        if self.structured:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "keep", "schema": labelling.json_schema(len(window)),
                                "strict": True}}
        body.update(self.extra)
        response = self.client.post(f"{self.endpoint}/chat/completions", json=body)
        if response.status_code >= 400 and self.structured:
            # Servers without structured output: ask again, parse what comes back.
            body.pop("response_format", None)
            response = self.client.post(f"{self.endpoint}/chat/completions", json=body)
        response.raise_for_status()
        message = (response.json().get("choices") or [{}])[0].get("message") or {}
        return labelling.parse_answer(message.get("content") or "", len(window))

    def describe(self):
        out = super().describe()
        out["model"] = self.model
        return out

    def close(self):
        self.client.close()


def last_logits(llm):
    """The logits of the last decoded token, without logits_all.

    `logits_all=True` allocates n_ctx x n_vocab floats -- with a 262,144-entry
    vocabulary, gigabytes. The context already holds the last row.
    """
    raw = np.ctypeslib.as_array(llm._ctx.get_logits(), shape=(llm._n_vocab,))
    if not np.all(np.isfinite(raw)):
        raise RuntimeError("logits contain nan/inf -- the context did not decode")
    return raw


class GGUFBackend(Backend):
    name = "gguf"

    def __init__(self, section, placement):
        try:
            import llama_cpp
        except ImportError as error:
            raise RuntimeError(
                "backend = \"gguf\" needs llama-cpp-python: pip install 'aimemory[gguf]' "
                "(it compiles llama.cpp; add CMAKE_ARGS=\"-DGGML_CUDA=on\" for NVIDIA)"
            ) from error
        path = os.path.expanduser(section["model"])
        if not os.path.isfile(path):
            raise RuntimeError(f"model file {path} does not exist -- run "
                               "`aimemory-extractor fetch`, or point [gguf] model at a .gguf")
        self.path = path
        self.placement = placement
        self.lock = threading.Lock()
        sidecar = os.path.join(os.path.dirname(path), framing.LABELMAP_FILE)
        self.labelmap = framing.LabelMap.load(sidecar) if os.path.isfile(sidecar) else None
        self.mode = "classifier" if self.labelmap else "generative"
        kwargs = {"model_path": path, "n_ctx": int(section.get("n_ctx", 4096)),
                  "n_gpu_layers": placement.n_gpu_layers, "main_gpu": placement.main_gpu,
                  "verbose": False, "logits_all": False}
        if int(section.get("threads", 0)) > 0:
            kwargs["n_threads"] = int(section["threads"])
        self.llm = llama_cpp.Llama(**kwargs)
        self.llama_cpp = llama_cpp

    def tokenize(self, text):
        return self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=False)

    def label(self, text, window):
        if not window:
            return {}
        with self.lock:
            if self.mode == "classifier":
                return self.classify(text, window)
            return self.generate(text, window)

    def classify(self, text, window):
        ids = framing.build(text, window, self.tokenize, self.labelmap)
        allowed = np.asarray(self.labelmap.output_ids)
        self.llm.reset()
        self.llm.eval(ids)
        kept = {}
        for slot in range(len(window)):
            logits = last_logits(self.llm)
            pick = int(allowed[int(np.argmax(logits[allowed]))])
            label = self.labelmap.id_to_label[pick]
            if label != "skip":
                kept[slot] = label
            self.llm.eval([pick])
        return kept

    def generate(self, text, window):
        grammar = self.llama_cpp.LlamaGrammar.from_string(labelling.gbnf(len(window)),
                                                          verbose=False)
        response = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": labelling.SYSTEM},
                      {"role": "user", "content": labelling.render_user(text, window)}],
            temperature=0.0, max_tokens=64 + 24 * len(window), grammar=grammar)
        content = ((response.get("choices") or [{}])[0].get("message") or {}).get("content")
        return labelling.parse_answer(content or "", len(window))

    def describe(self):
        out = super().describe()
        out.update({"model": self.path, "placement": self.placement.to_json()})
        return out


class MLXBackend(Backend):
    name = "mlx"

    def __init__(self, section, placement):
        try:
            import mlx.core as mx
            from mlx_lm import load
        except ImportError as error:
            raise RuntimeError("backend = \"mlx\" needs mlx-lm, on Apple Silicon: "
                               "pip install 'aimemory[mlx]'") from error
        path = os.path.expanduser(section["model"])
        self.path = path
        self.placement = placement
        self.mx = mx
        self.model, self.tokenizer = load(path)
        self.lock = threading.Lock()
        sidecar = os.path.join(path, framing.LABELMAP_FILE) if os.path.isdir(path) else ""
        self.labelmap = framing.LabelMap.load(sidecar) if sidecar and os.path.isfile(sidecar) \
            else None
        self.mode = "classifier" if self.labelmap else "generative"

    def tokenize(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def label(self, text, window):
        if not window:
            return {}
        with self.lock:
            if self.mode == "classifier":
                return self.classify(text, window)
            return self.generate(text, window)

    def classify(self, text, window):
        from mlx_lm.models.cache import make_prompt_cache

        mx = self.mx
        ids = framing.build(text, window, self.tokenize, self.labelmap)
        allowed = np.asarray(self.labelmap.output_ids)
        cache = make_prompt_cache(self.model)
        logits = self.model(mx.array([ids]), cache=cache)[0, -1]
        kept = {}
        for slot in range(len(window)):
            row = np.array(logits.astype(mx.float32))
            pick = int(allowed[int(np.argmax(row[allowed]))])
            label = self.labelmap.id_to_label[pick]
            if label != "skip":
                kept[slot] = label
            logits = self.model(mx.array([[pick]]), cache=cache)[0, -1]
        return kept

    def generate(self, text, window):
        from mlx_lm import generate

        messages = [{"role": "system", "content": labelling.SYSTEM},
                    {"role": "user", "content": labelling.render_user(text, window)}]
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        answer = generate(self.model, self.tokenizer, prompt=prompt,
                          max_tokens=64 + 24 * len(window), verbose=False)
        return labelling.parse_answer(answer, len(window))

    def describe(self):
        out = super().describe()
        out.update({"model": self.path, "placement": self.placement.to_json()})
        return out


def load(config):
    """The backend the config names, placed by `device.choose`."""
    from . import config as configuration
    from . import device

    backend = config["backend"]
    if backend == "none":
        raise RuntimeError("backend = \"none\": there is nothing for a daemon to run. "
                           "Configure a backend in extractor.toml.")
    if backend == "openai":
        return OpenAIBackend(config["openai"], configuration.api_key(config))
    section = config[backend]
    placement = device.choose(backend, config["device"],
                              int(config["gguf"].get("gpu_min_free_mb", 6000)))
    if backend == "gguf":
        return GGUFBackend(section, placement)
    return MLXBackend(section, placement)
