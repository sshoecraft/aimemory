"""The proxy and memory service: one HTTP server, many identities.

Point an unmodified OpenAI/Anthropic client at it and it gets memory; point an
app that cannot import Python at its memory routes and it gets the same library
behind JSON.

Identity comes from, in order: the URL path (`/i/<identity>/...`), the
`X-AIMemory-Identity` header, then `--identity`. The path form exists because
every client can set a base URL, and not every client can set headers:

    http://<this-host>:8080/i/aitrader/v1      an OpenAI base URL for "aitrader"

Chat routes (`/v1/chat/completions`, `/v1/messages`), per request:

    1. strip any block this process wrote          (a retry guard; wire.py)
    2. record the tool results in the transcript   (observed events, idempotent)
    3. build the block from the identity's live rows, record what went in
    4. attach it to the last user message; forward with the system prompt
       byte-identical to what arrived
    5. reply with X-AIMemory-Episode and X-AIMemory-Request headers, so an app
       that never imports aimemory can report an outcome later

and the newest user message is queued for capture after step 3, so the write is
done before the reply reaches the client. The proxy never sends a request of its
own upstream.

Memory routes, under `/i/<identity>/aimemory/` (each a thin call into the
library method of the same name):

    POST begin     {messages, system?, episode?, placement?}
                                                 -> injected messages, request_id
    POST end       {episode, messages, request_id?, system?, reply?,
                    finish_reason?, capture?}    -> captures the newest user turn;
                                                    with request_id, labels the reply
    POST tool      {episode, call_id, name, arguments, result, is_error?}
    POST outcome   {episode | request, result, evidence?, data?}
    POST context   {query, episode?, present?, mentions?, mention_exempt_kinds?}
                                                 -> the block and its request_id
    GET  stats

The episode of a chat request is a hash of (identity, system prompt, first user
message), so the transcript a client resends every turn maps to one episode. A
client may pin it with an `X-AIMemory-Episode` header instead.

Stdlib http.server is deliberate: no framework dependency for a localhost
daemon, and thread-per-connection matches the thread-affine sqlite handles.
"""

import hashlib
import json
import os
import signal
import socket
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import httpx

from .. import __version__
from ..capture import turn_seqs
from ..recall import build_block, query_text
from . import wire
from .identity import normalize

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
}
DROP_REQUEST = HOP_BY_HOP | {"content-length", "host", "accept-encoding"}
DROP_RESPONSE = HOP_BY_HOP | {"content-length", "content-encoding"}

ROUTES = {
    "/v1/chat/completions": wire.OPENAI,
    "/v1/messages": wire.ANTHROPIC,
}

MEMORY_ROUTES = {"begin", "end", "tool", "outcome", "context", "stats"}

#: Per request, `X-AIMemory-Capture: off` keeps the user turn out of memory while
#: recall still runs. For an app whose "user" messages are pages it generates --
#: a status page restating what is true now -- storing every page stores state
#: that is wrong by the next one. Tool results are still recorded: they are
#: outcomes, not memories.
CAPTURE_HEADER = "X-AIMemory-Capture"
CAPTURE_OFF = {"off", "0", "false", "no"}


def capture_wanted(headers):
    value = headers.get(CAPTURE_HEADER)
    return value is None or value.strip().lower() not in CAPTURE_OFF


#: Per request, `X-AIMemory-Query: <text>` is what recall searches with, in
#: place of the newest user message: a client that knows the request's cue
#: (the chat line being answered, the task being decided) says so.
QUERY_HEADER = "X-AIMemory-Query"

TEE_LIMIT = 4 * 1024 * 1024
MAX_REQUEST = 64 * 1024 * 1024

#: Seconds an idle client connection is kept before it is closed. Without a
#: timeout a client that opens a connection and sends nothing holds a thread
#: and a connection slot for ever.
IDLE_TIMEOUT = 300.0

#: Default seconds between bytes from the upstream before a request fails. A
#: streamed reply resets it on every chunk, so it bounds a stall, not a
#: generation.
UPSTREAM_TIMEOUT = 600.0

CREDENTIAL_HEADERS = {"authorization", "x-api-key"}


def valid_target(path):
    """True for an origin-form request target the upstream URL can be built
    from: it starts with one "/", and has no "@", backslash or dot-dot
    segment, raw or percent-encoded. The upstream URL is the upstream base
    plus this path, so "@evil:80/x" made it http://upstream@evil:80/x -- a
    request to any host, with the upstream credential attached."""
    if not path.startswith("/") or path.startswith("//"):
        return False
    lowered = path.split("?", 1)[0].lower()
    if "@" in lowered or "\\" in lowered or "%5c" in lowered:
        return False
    decoded = lowered.replace("%2e", ".").replace("%2f", "/")
    return not any(segment == ".." for segment in decoded.split("/"))


def route_flavor(route, headers):
    """The wire flavour a non-chat route speaks, for its credential header:
    Anthropic's routes live under /v1/messages (count_tokens, batches) and
    /v1/complete, or carry anthropic-version."""
    path = urlsplit(route or "").path
    if path.startswith("/v1/messages") or path.startswith("/v1/complete") or \
            headers.get("anthropic-version"):
        return wire.ANTHROPIC
    return wire.OPENAI


def split_identity(path):
    """('/i/aitrader/v1/messages') -> ('aitrader', '/v1/messages'); else (None, path)."""
    parts = urlsplit(path)
    route = parts.path
    if route.startswith("/i/"):
        rest = route[3:]
        name, slash, tail = rest.partition("/")
        if name:
            route = "/" + tail if slash else "/"
            return name, route + (f"?{parts.query}" if parts.query else "")
    return None, path


def episode_id(identity, system, first_user):
    digest = hashlib.sha256()
    for part in (identity, system or "", first_user or ""):
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()[:32]


def load_identity_keys(path):
    """{api_key: set of identities, or {"*"}}."""
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    out = {}
    for key, allowed in raw.items():
        if allowed == "*":
            out[key] = {"*"}
        elif isinstance(allowed, str):
            out[key] = {normalize(allowed)}
        else:
            out[key] = {normalize(name) for name in allowed}
    return out


class Proxy:
    """Holds everything a request needs. One instance per process."""

    def __init__(self, identities, config, upstream, identity="default", api_key="",
                 upstream_key="", token_budget=1200, per_read_max=8, pinned_budget=300,
                 inject=True, capture=True, verbose=False, dump=False, trace=False,
                 identity_keys=None, upstream_timeout=UPSTREAM_TIMEOUT):
        self.identities = identities
        self.config = config
        self.upstream = upstream.rstrip("/")
        self.identity = normalize(identity)
        self.api_key = api_key
        self.upstream_key = upstream_key
        self.token_budget = token_budget
        self.per_read_max = per_read_max
        self.pinned_budget = pinned_budget
        self.inject = inject
        self.capture = capture
        self.verbose = verbose
        self.dump = dump
        self.trace = trace
        self.identity_keys = identity_keys

        self.client = httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=upstream_timeout, write=60.0, pool=15.0),
            follow_redirects=False)

        self.lock = threading.Lock()
        self.injected = 0
        self.requests = 0
        self.tool_events = 0
        self.empty_replies = 0
        self.last_forwarded = None

    @property
    def writes(self):
        return self.identities.writes

    def log(self, message):
        if self.verbose:
            print(f"[aimemory] {message}", flush=True)

    def show(self, direction, label, payload):
        if not self.dump:
            return
        with self.lock:
            print(f"[aimemory] {direction} {label}", flush=True)
            print(payload, flush=True)

    # -- identity and authorisation -------------------------------------------

    def resolve(self, path, headers):
        """(identity, route) for a request path and headers."""
        named, route = split_identity(path)
        identity = named or headers.get("X-AIMemory-Identity") or self.identity
        return normalize(identity), route

    @property
    def keyed(self):
        """True when inbound requests must present a key."""
        return self.identity_keys is not None or bool(self.api_key)

    def presented_key(self, headers):
        # HTTPMessage lookups ignore case: "authorization" and "X-Api-Key"
        # are found as well as the canonical spellings.
        token = (headers.get("Authorization") or "").strip()
        if token[:7].lower() == "bearer ":
            token = token[7:].strip()
        return token or (headers.get("x-api-key") or "").strip()

    def authorized(self, headers, identity):
        key = self.presented_key(headers)
        if self.identity_keys is not None:
            allowed = self.identity_keys.get(key)
            return bool(allowed) and ("*" in allowed or identity in allowed)
        if not self.api_key:
            return True
        return key == self.api_key

    # -- the chat path ------------------------------------------------------------

    def episode_for(self, flavor, body, messages, identity, headers):
        pinned = headers.get("X-AIMemory-Episode")
        if pinned:
            return pinned.strip()[:64]
        users = wire.user_texts(messages)
        first = users[0][1] if users else ""
        return episode_id(identity, wire.system_text(body, flavor, messages), first)

    def prepare(self, flavor, body, headers, identity):
        """Strip, record tools, recall, attach. Returns (body, meta)."""
        meta = {"identity": identity, "episode": None, "request": None}
        messages = body.get("messages")
        if not isinstance(messages, list):
            return body, meta

        cleaned = wire.strip_messages(messages)
        if cleaned is not messages:
            body = dict(body, messages=cleaned)
            messages = cleaned

        episode = self.episode_for(flavor, body, messages, identity, headers)
        meta["episode"] = episode
        memory = self.identities.memory(identity)

        if self.capture:
            for result in wire.tool_results(messages, flavor):
                verdict = memory.record_tool(episode, result["call_id"], result["name"],
                                             result["arguments"], result["result"],
                                             is_error=result["is_error"])
                with self.lock:
                    self.tool_events += 1
                if verdict:
                    self.log(f"{identity} tool {result['name']} -> {verdict}")

        if not self.inject:
            return body, meta

        index = wire.last_user_index(messages)
        if index < 0 or wire.is_tool_result_turn(messages[index].get("content")) or \
                wire.in_tool_loop(messages, index):
            # Nowhere legal to attach: between a tool_use and its result is a
            # protocol error on the Anthropic side, and inside an OpenAI tool
            # loop the newest user message is an old one.
            return body, meta

        request_id = uuid.uuid4().hex
        present = wire.request_text(body, flavor, messages)
        # What to search with: the client's own cue when it sends one, else
        # the newest user message -- for a long one, its parts not already
        # stored (a generated page is searched by what changed on it).
        query = headers.get(QUERY_HEADER)
        if not query:
            query = query_text(memory.store, identity, wire.last_user_text(messages),
                               self.config.query_max_chars)
        block = build_block(
            self.identities, identity, query,
            self.per_read_max, self.token_budget, self.config.relevance_floor,
            self.pinned_budget, policy=memory.reranker(), explore=self.config.explore,
            depth=self.config.rerank_depth, holdback=self.config.holdback,
            rng=memory.rng, episode=episode, request_id=request_id, present=present,
            learning=self.config.learn, half_life_days=self.config.half_life_days,
            interleave=self.config.interleave, gate=memory.gate(),
            gate_explore=self.config.gate_explore)
        meta["request"] = request_id
        if block is None:
            return body, meta
        # What the request showed the model besides the block: the reply's
        # words that also appear here prove nothing about the block. Held for
        # this request only, never stored.
        meta["present"] = present

        updated, attached = wire.attach_block(messages, block.text)
        if not attached:
            return body, meta

        with self.lock:
            self.injected += 1
        self.log(f"{identity} inject {block.shown} memories "
                 f"(~{block.tokens} tok, {block.withheld} withheld)")
        if self.trace:
            from ..inject import describe
            with self.lock:
                for memory_row in block.memories:
                    score = f"cos={memory_row.cosine:.2f}" if memory_row.cosine else "pinned  "
                    print(f"[aimemory] {identity} inject    {score} {describe(memory_row)}",
                          flush=True)
        return dict(body, messages=updated), meta

    def capture_turn(self, forwarded, meta):
        """Queue the newest user message for capture, as the request goes upstream.

        Submitted after recall, so a turn never retrieves itself, and before the
        model answers, so the write is done long before the reply reaches the
        client. Submitted after the reply instead, a client that sends its next
        request at once -- an agent opening a new conversation -- beat the write
        (about 36 ms to the vector row, measured) and recalled nothing.

        The user's words are captured whether or not the model then answers: what
        the user said does not depend on the reply. A retried turn is a no-op,
        because the event's (source, seq) is unique. The seq is the turn's words
        and how many identical turns precede it (capture.turn_seqs), not its
        position: two conversations that open the same way share an episode, and
        by position the second one's turns were replays of the first one's.
        """
        if not self.capture or not meta.get("episode"):
            return
        users = wire.user_texts(wire.strip_messages(forwarded.get("messages") or []))
        if not users:
            return
        memory = self.identities.memory(meta["identity"])
        episode = meta["episode"]
        texts = [text for position, text in users]
        if not memory.ingest_async([("user", texts[-1])], source=f"turn:{episode}",
                                   episode=episode, seqs=turn_seqs(texts)[-1:]):
            self.log(f"{meta['identity']} capture dropped, write queue full")

    def finish(self, flavor, forwarded, reply_text, meta, reason="", tool_args=None):
        """After a response: have the reply read for which injected memories it
        used (on the write queue; the reply is read and discarded, never
        stored), and report a reply with no content."""
        if meta.get("request") and "present" in meta and reason != "aborted":
            memory = self.identities.memory(meta["identity"])
            if not memory.reply(meta["request"], reply_text, present=meta["present"],
                                tool_args=tool_args, finish_reason=reason):
                self.log(f"{meta['identity']} reply labels dropped, write queue full")
        # A reply that is only tool calls has no text and is not empty.
        if reason in ("aborted", "tool_calls", "tool_use") or reply_text.strip():
            return
        with self.lock:
            self.empty_replies += 1
        if reason == "length":
            print(f"[aimemory] {meta['identity']} model returned no content and hit "
                  "its token limit -- usually thinking left on; the proxy forwards "
                  "generation parameters untouched", flush=True)

    # -- upstream ---------------------------------------------------------------------

    def upstream_url(self, route):
        return f"{self.upstream}{route}"

    def upstream_headers(self, flavor, headers):
        """Headers to send upstream. The client's credentials are relayed
        only when this proxy neither holds an upstream key nor takes keys of
        its own (then the client's key was for the proxy). Header names are
        compared without case: a lowercase "authorization" used to survive
        beside the upstream key and reach the upstream."""
        replace = bool(self.upstream_key) or self.keyed
        out = {}
        for name, value in headers.items():
            lower = name.lower()
            if lower in DROP_REQUEST or lower.startswith("x-aimemory-"):
                continue
            if replace and lower in CREDENTIAL_HEADERS:
                continue
            out[name] = value
        if self.upstream_key:
            if flavor == wire.ANTHROPIC:
                out["x-api-key"] = self.upstream_key
            else:
                out["Authorization"] = f"Bearer {self.upstream_key}"
        return out

    # -- memory routes ---------------------------------------------------------------

    def memory_route(self, action, identity, payload):
        """Dispatch a memory route. Returns (status, json)."""
        from ..conversation import Conversation, Turn

        memory = self.identities.memory(identity)
        if action == "stats":
            return 200, memory.stats()
        if action == "context":
            block = memory.context(payload.get("query") or "", episode=payload.get("episode"),
                                   present=payload.get("present") or "",
                                   mentions=payload.get("mentions"),
                                   mention_exempt_kinds=payload.get("mention_exempt_kinds") or ())
            return 200, block_json(block)
        if action == "begin":
            messages = payload.get("messages")
            if not isinstance(messages, list):
                return 400, {"error": "begin needs messages"}
            conv = Conversation(memory, episode=payload.get("episode"),
                                placement=payload.get("placement") or "block")
            turn = conv.begin(messages, system=payload.get("system"))
            out = {"episode": conv.episode, "request_id": turn.request_id,
                   "messages": turn.messages, "system": turn.system}
            out.update(block_json(turn.block))
            return 200, out
        if action == "end":
            episode = payload.get("episode")
            messages = payload.get("messages")
            if not episode or not isinstance(messages, list):
                return 400, {"error": "end needs episode and messages"}
            conv = Conversation(memory, episode=episode,
                                capture=payload.get("capture", True) is not False)
            turn = Turn(payload.get("request_id") or "", messages, None, messages)
            reply = conv.end(turn, payload.get("reply") or {"role": "assistant", "content": ""})
            if payload.get("request_id"):
                # Labels for what the request injected: the reply is read
                # against the messages without any memory block in them.
                from ..backends import tool_calls
                from ..capture import message_text, request_text
                memory.reply(payload["request_id"], message_text(reply.get("content")),
                             present=request_text(wire.strip_messages(messages),
                                                  payload.get("system")),
                             tool_args=[args for _, _, args in tool_calls(reply)],
                             finish_reason=payload.get("finish_reason"))
            return 200, {"ok": True, "episode": episode}
        if action == "tool":
            for field in ("episode", "call_id"):
                if not payload.get(field):
                    return 400, {"error": f"tool needs {field}"}
            verdict = memory.record_tool(payload["episode"], payload["call_id"],
                                         payload.get("name") or "",
                                         payload.get("arguments") or {},
                                         payload.get("result") or "",
                                         is_error=payload.get("is_error"))
            return 200, {"ok": True, "outcome": verdict}
        if action == "outcome":
            result = payload.get("result")
            if result not in ("success", "failure"):
                return 400, {"error": "result must be 'success' or 'failure'"}
            try:
                outcome_id = memory.outcome(payload.get("episode"), result,
                                            evidence=payload.get("evidence") or "",
                                            data=payload.get("data"), origin="http",
                                            request_id=payload.get("request"))
            except ValueError as error:
                return 400, {"error": str(error)}
            return 200, {"ok": True, "outcome_id": outcome_id}
        return 404, {"error": f"unknown memory route {action}"}

    def health(self, authorized=True):
        """The proxy's state. To a caller without a key, when keys are
        required, only that it is up: the rest names the upstream, the
        package path and the traffic."""
        if not authorized:
            return {"status": "ok", "version": __version__}
        writes = self.writes.stats() if self.writes else {}
        extractor = self.identities.extractor
        return {
            "status": "ok",
            "version": __version__,
            "package": PACKAGE,
            "identity": self.identity,
            "upstream": self.upstream,
            "profile": self.identities.profile,
            "embedder": self.identities.embedder.name,
            "requests": self.requests,
            "injected": self.injected,
            "tool_events": self.tool_events,
            "empty_replies": self.empty_replies,
            "writes": writes,
            "extractor": extractor.describe() if extractor else "none",
        }

    def close(self):
        self.client.close()


def block_json(block):
    if block is None:
        return {"block": None, "injected": [], "memories": []}
    return {
        "block": block.text,
        "injected": [m.id for m in block.memories],
        "request_id": getattr(block, "request_id", None),
        "memories": [{"id": m.id, "text": m.text, "kind": m.kind,
                      "attribution": m.attribution, "cosine": round(m.cosine or 0.0, 4),
                      "p_help": None if m.p_help is None else round(m.p_help, 4),
                      "explore": bool(m.explore)} for m in block.memories],
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "aimemory-proxy"
    timeout = IDLE_TIMEOUT

    @property
    def proxy(self):
        return self.server.proxy

    def log_message(self, fmt, *args):
        if self.proxy.verbose:
            sys.stderr.write(f"[aimemory] {self.address_string()} {fmt % args}\n")

    def send_json(self, status, payload, extra_headers=None):
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def refuse(self, status, message):
        """Answer with an error and close: after a malformed request the
        connection cannot be trusted to frame the next one."""
        self.close_connection = True
        self.send_json(status, {"error": {"message": message, "type": "invalid_request_error"}},
                       {"Connection": "close"})

    def target_ok(self):
        if valid_target(self.path):
            return True
        self.refuse(400, "request target must be a path starting with /")
        return False

    def read_body(self):
        """The request body, or None after refusing it. Only a plain
        Content-Length body is read: a chunked body would have been left on
        the connection as the next request, and a negative length read
        until the client closed, past MAX_REQUEST."""
        if self.headers.get("Transfer-Encoding"):
            self.refuse(411, "a Content-Length body is required")
            return None
        raw = (self.headers.get("Content-Length") or "0").strip()
        if not raw.isdigit():
            self.refuse(400, "Content-Length must be a non-negative integer")
            return None
        length = int(raw)
        if length > MAX_REQUEST:
            self.refuse(413, "request too large")
            return None
        return self.rfile.read(length) if length else b""

    def do_GET(self):
        proxy = self.proxy
        if not self.target_ok():
            return
        identity, route = proxy.resolve(self.path, self.headers)
        path_only = urlsplit(route).path
        if path_only in ("/health", "/"):
            authorized = not proxy.keyed or proxy.authorized(self.headers, identity)
            self.send_json(200, proxy.health(authorized=authorized))
            return
        if path_only.startswith("/aimemory/"):
            if not proxy.authorized(self.headers, identity):
                self.send_json(401, {"error": "invalid api key for this identity"})
                return
            action = path_only[len("/aimemory/"):].strip("/")
            if action != "stats":
                self.send_json(405, {"error": f"{action} is POST"})
                return
            self.respond_memory(action, identity, {})
            return
        if not proxy.authorized(self.headers, identity):
            self.send_json(401, {"error": {"message": "invalid api key",
                                           "type": "authentication_error"}})
            return
        self.forward(None, None, route=route)

    def do_POST(self):
        proxy = self.proxy
        if not self.target_ok():
            return
        identity, route = proxy.resolve(self.path, self.headers)
        if not proxy.authorized(self.headers, identity):
            # The body is left unread, so the connection cannot carry another
            # request.
            self.close_connection = True
            self.send_json(401, {"error": {"message": "invalid api key for this identity",
                                           "type": "authentication_error"}},
                           {"Connection": "close"})
            return
        raw = self.read_body()
        if raw is None:
            return

        path_only = urlsplit(route).path
        if path_only.startswith("/aimemory/"):
            try:
                payload = json.loads(raw) if raw else {}
            except ValueError:
                self.send_json(400, {"error": "body is not JSON"})
                return
            self.respond_memory(path_only[len("/aimemory/"):].strip("/"), identity,
                                payload if isinstance(payload, dict) else {})
            return

        flavor = ROUTES.get(path_only)
        if flavor is None:
            self.forward(None, raw, route=route)
            return
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            self.forward(None, raw, route=route)
            return

        with proxy.lock:
            proxy.requests += 1
        meta = {"identity": identity, "episode": None, "request": None}
        try:
            forwarded, meta = proxy.prepare(flavor, body, self.headers, identity)
        except Exception as error:
            # Memory must never take the endpoint down. Forward what arrived.
            print(f"[aimemory] injection failed, forwarding unmodified: "
                  f"{type(error).__name__}: {error}", flush=True)
            forwarded = body
        try:
            if capture_wanted(self.headers):
                proxy.capture_turn(forwarded, meta)
        except Exception as error:
            print(f"[aimemory] capture submit failed: {error}", flush=True)

        proxy.last_forwarded = forwarded
        sent = json.dumps(forwarded).encode("utf-8")
        proxy.show("-->", f"{route} ({len(sent)} bytes)",
                   json.dumps(forwarded, indent=2, ensure_ascii=False))
        self.forward(flavor, sent, forwarded, route=route, meta=meta)

    def respond_memory(self, action, identity, payload):
        if action not in MEMORY_ROUTES:
            self.send_json(404, {"error": f"unknown memory route {action!r}"})
            return
        try:
            status, out = self.proxy.memory_route(action, identity, payload)
        except Exception as error:
            status, out = 500, {"error": f"{type(error).__name__}: {error}"}
        self.send_json(status, out, {"X-AIMemory-Identity": identity})

    def forward(self, flavor, raw, forwarded=None, route=None, meta=None):
        """Relay to upstream, streaming the response back as it arrives."""
        proxy = self.proxy
        url = proxy.upstream_url(route or self.path)
        headers = proxy.upstream_headers(flavor or route_flavor(route or self.path, self.headers),
                                         self.headers)
        started = False

        def send_head(response, framing):
            nonlocal started
            self.send_response(response.status_code)
            for name, value in response.headers.items():
                if name.lower() in DROP_RESPONSE:
                    continue
                self.send_header(name, value)
            if meta and meta.get("episode"):
                self.send_header("X-AIMemory-Episode", meta["episode"])
                self.send_header("X-AIMemory-Identity", meta["identity"])
                if meta.get("request"):
                    self.send_header("X-AIMemory-Request", meta["request"])
            for name, value in framing:
                self.send_header(name, value)
            self.end_headers()
            started = True

        try:
            with proxy.client.stream(self.command, url, content=raw,
                                     headers=headers) as response:
                streaming = "text/event-stream" in (response.headers.get("content-type") or "")
                if streaming:
                    send_head(response, [("Transfer-Encoding", "chunked")])
                    reply, reason, tool_args = self.pump_chunked(response, flavor)
                    proxy.show("<--", f"{response.status_code} streamed",
                               reply or "(no assistant text in the stream)")
                else:
                    # Read whole before answering: an upstream that fails
                    # mid-body is then still a clean 502, not a status line
                    # written after another one.
                    payload = response.read()
                    send_head(response, [("Content-Length", str(len(payload)))])
                    self.wfile.write(payload)
                    reply, reason, tool_args = self.decode_body(payload, flavor, response)
                    proxy.show("<--", f"{response.status_code} ({len(payload)} bytes)",
                               self.pretty(payload))
                status = response.status_code

        except httpx.HTTPError as error:
            if started:
                # The client already has a status line; all that can be done
                # is to end the connection.
                self.close_connection = True
                return
            self.send_json(502, {"error": {"message": f"upstream request failed: {error}",
                                           "type": "upstream_error"}})
            return
        except (BrokenPipeError, ConnectionResetError):
            return

        if flavor and forwarded is not None and status < 400 and meta:
            try:
                proxy.finish(flavor, forwarded, reply, meta, reason, tool_args)
            except Exception as error:
                print(f"[aimemory] reply check failed: {error}", flush=True)

    def pump_chunked(self, response, flavor):
        """Relay a streamed reply as chunks. An upstream that dies mid-stream
        ends the chunked body cleanly (the terminating chunk, then close):
        before, the error handler wrote a second status line into the body."""
        buffer = bytearray()
        overflow = False
        try:
            try:
                for chunk in response.iter_bytes():
                    if not chunk:
                        continue
                    self.wfile.write(b"%X\r\n" % len(chunk))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    if not overflow:
                        buffer += chunk
                        if len(buffer) > TEE_LIMIT:
                            overflow = True
                            buffer = bytearray()
            except httpx.HTTPError as error:
                self.proxy.log(f"upstream stream ended early: {error}")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                self.close_connection = True
                return "", "aborted", []
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return "", "aborted", []
        if overflow or not flavor:
            return "", "oversized", []
        raw = bytes(buffer)
        return (wire.assistant_text_from_sse(raw, flavor),
                wire.stop_reason_from_sse(raw, flavor),
                wire.reply_tool_arguments_from_sse(raw, flavor))

    @staticmethod
    def pretty(payload):
        try:
            return json.dumps(json.loads(payload), indent=2, ensure_ascii=False)
        except ValueError:
            return payload.decode("utf-8", errors="replace")

    def decode_body(self, payload, flavor, response):
        if not flavor or response.status_code >= 400:
            return "", "", []
        try:
            body = json.loads(payload)
        except ValueError:
            return "", "", []
        return (wire.assistant_text(body, flavor), wire.stop_reason(body, flavor),
                wire.reply_tool_arguments(body, flavor))


def busy_response():
    body = json.dumps({"error": {"message": "proxy at connection limit",
                                 "type": "overloaded_error"}}).encode("utf-8")
    head = ("HTTP/1.1 503 Service Unavailable\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n"
            "Retry-After: 1\r\n"
            "\r\n").encode("ascii")
    return head + body


BUSY = busy_response()


class Server(ThreadingHTTPServer):
    """ThreadingHTTPServer with a ceiling on concurrent connections. A
    connection that cannot get a slot is refused with 503 before a thread
    exists for it."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, proxy, max_connections=64):
        self.slots = threading.BoundedSemaphore(max_connections)
        self.max_connections = max_connections
        self.held = 0
        self.refused = 0
        self.counter_lock = threading.Lock()
        super().__init__(address, Handler)
        self.proxy = proxy

    def in_flight(self):
        with self.counter_lock:
            return self.held

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            with self.counter_lock:
                self.refused += 1
            try:
                request.sendall(BUSY)
                request.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            self.close_request(request)
            return
        with self.counter_lock:
            self.held += 1
        super().process_request(request, client_address)

    def release(self):
        with self.counter_lock:
            self.held -= 1
        self.slots.release()

    def shutdown_request(self, request):
        try:
            super().shutdown_request(request)
        finally:
            self.release()


def interrupt(signum, frame):
    """SIGTERM as Ctrl-C. `kill`, systemd and docker stop a process with
    SIGTERM, whose default action ends it on the spot, and every capture still
    in the write queue -- user turns not yet stored -- went with it."""
    raise KeyboardInterrupt


def serve(proxy, host="0.0.0.0", port=8080, max_connections=64, ready=None):
    httpd = Server((host, port), proxy, max_connections=max_connections)
    if proxy.writes is None:
        proxy.identities.start_writes()
    print(f"[aimemory] aimemory {__version__} from {PACKAGE}", flush=True)
    print(f"[aimemory] proxy on http://{host}:{httpd.server_address[1]} -> {proxy.upstream}",
          flush=True)
    print(f"[aimemory] identity={proxy.identity} profile={proxy.identities.profile} "
          f"embedder={proxy.identities.embedder.name}", flush=True)
    if ready is not None:
        ready(httpd)
    # Only the main thread may set a signal handler; serve() run on another
    # thread leaves SIGTERM to whoever owns the process.
    handles_term = threading.current_thread() is threading.main_thread()
    if handles_term:
        previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[aimemory] shutting down", flush=True)
    finally:
        httpd.server_close()
        if proxy.writes is not None:
            proxy.writes.drain(timeout=10.0)
            proxy.writes.stop()
        proxy.close()
        if handles_term:
            signal.signal(signal.SIGTERM,
                          previous if previous is not None else signal.SIG_DFL)
