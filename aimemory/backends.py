"""The app's model, for `Conversation.send()`.

These call the model the APP is using, on the app's behalf, for the app's own
turn. aimemory never makes requests of its own to a model: there is no
extraction call, no summarising call, nothing that would land in the app's
cache uninvited. An app that runs its own loop needs none of this -- it calls
`Conversation.begin()` and `end()` around its own model call.

A backend is anything with:

    generate(messages, tools=None, **params) -> reply

where `reply` is an OpenAI-format assistant message dict
({"role": "assistant", "content": ..., "tool_calls": [...]}) or a full
chat-completion response, which `normalize_reply` reduces to the message.
"""

import json
import threading


class BackendError(RuntimeError):
    pass


def normalize_reply(reply):
    """An assistant message dict from whatever a backend returned."""
    if reply is None:
        return {"role": "assistant", "content": ""}
    if isinstance(reply, str):
        return {"role": "assistant", "content": reply}
    if isinstance(reply, dict):
        if "choices" in reply:
            choices = reply.get("choices") or []
            if not choices:
                return {"role": "assistant", "content": ""}
            message = choices[0].get("message") or {}
            return dict(message, role="assistant")
        if reply.get("role") == "assistant" or "content" in reply or "tool_calls" in reply:
            return dict(reply, role="assistant")
    raise BackendError(f"cannot read a reply of type {type(reply).__name__}")


def tool_calls(message):
    """[(call_id, name, arguments_dict)] from an assistant message: OpenAI's
    `tool_calls`, or Anthropic's `tool_use` content blocks."""
    out = []
    content = message.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                out.append((block.get("id") or "", block.get("name") or "",
                            block.get("input") or {}))
    for call in message.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        function = call.get("function") or {}
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except ValueError:
                arguments = {"raw": arguments}
        out.append((call.get("id") or "", function.get("name") or "", arguments or {}))
    return out


class HTTPBackend:
    """Any OpenAI-compatible chat-completions endpoint: vLLM, llama-server,
    Ollama's /v1, OpenAI itself."""

    def __init__(self, endpoint, model, api_key="", timeout=600.0, extra=None):
        import httpx

        self.endpoint = endpoint.rstrip("/")
        if not self.endpoint.endswith("/v1"):
            self.endpoint += "/v1"
        self.model = model
        self.extra = dict(extra or {})
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.Client(timeout=timeout, headers=headers)

    def generate(self, messages, tools=None, **params):
        body = {"model": self.model, "messages": messages}
        body.update(self.extra)
        body.update(params)
        if tools:
            body["tools"] = tools
        response = self.client.post(f"{self.endpoint}/chat/completions", json=body)
        if response.status_code >= 400:
            raise BackendError(f"{response.status_code}: {response.text[:500]}")
        return normalize_reply(response.json())

    def close(self):
        self.client.close()


class LlamaCppBackend:
    """A llama-cpp-python `Llama` the app already loaded.

    llama-cpp-python is not a dependency of aimemory; this only wraps an object
    the app created. A llama.cpp context is not thread-safe, so every call takes
    `lock` -- pass the same lock the app holds around its own generation.
    """

    def __init__(self, llama, lock=None):
        if not hasattr(llama, "create_chat_completion"):
            raise TypeError("LlamaCppBackend needs a llama_cpp.Llama (create_chat_completion)")
        self.llama = llama
        self.lock = lock or threading.Lock()

    def generate(self, messages, tools=None, **params):
        kwargs = dict(params)
        if tools:
            kwargs["tools"] = tools
        with self.lock:
            response = self.llama.create_chat_completion(messages=messages, **kwargs)
        return normalize_reply(response)
