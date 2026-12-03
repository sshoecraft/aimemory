"""The turn interface: two phases, with the model call between them.

    conv = memory.conversation()                 # an episode
    turn = conv.begin(messages, tools=TOOLS)     # inject memory, record what went in
    reply = <the model answers turn.messages>    # the app, a backend, or the proxy
    conv.end(turn, reply)                        # capture the user's turn, note tool calls
    conv.tool_result(call_id, text, is_error)    # after the app runs a tool
    conv.outcome("success", evidence="ci-8291")  # whenever the app knows

Two phases rather than one call because the proxy must stream the upstream
response untouched, and an app with its own loop must not have to give it up.
`send()` composes the phases for apps that want the library to drive.

The library owns every step around the model call. Apps that wire these steps
themselves get one of them silently wrong -- that is why `api.py` exists -- and
learning adds two more steps that are easy to forget: recording what was
injected, and tying the outcome to the episode.
"""

import uuid

from .backends import normalize_reply, tool_calls
from .capture import message_text, request_text, turn_seqs


class Turn:
    def __init__(self, request_id, messages, block, original):
        self.request_id = request_id
        self.messages = messages          # what to send to the model
        self.block = block                # the injected Block, or None
        self.original = original          # what the caller passed
        self.reply = None

    @property
    def injected(self):
        return self.block.memories if self.block else []

    def __repr__(self):
        return f"<Turn {self.request_id[:8]} injected={len(self.injected)}>"


class Conversation:
    """One episode. Every request in it shares the episode id, so an outcome
    reported at the end is credited to everything injected along the way."""

    def __init__(self, memory, episode=None, placement="block", capture=True):
        self.memory = memory
        self.episode = episode or uuid.uuid4().hex
        self.placement = placement
        self.capture = capture
        self.calls = {}               # call_id -> (name, arguments)
        self.turns = []

    def begin(self, messages, tools=None, system=None, query=None):
        """Inject memory for the newest user message. Returns a Turn whose
        `messages` go to the model (and `system`, for placement='system').

        `query` overrides what is searched with. By default it is the newest
        user message, or for a long one its parts not already stored
        (`recall.query_text`)."""
        messages = list(messages or [])
        if query is None:
            query = ""
            for message in reversed(messages):
                if isinstance(message, dict) and message.get("role") == "user":
                    query = message_text(message.get("content"))
                    if query.strip():
                        break
            from .recall import query_text
            query = query_text(self.memory.store, self.memory.identity, query,
                               self.memory.config.query_max_chars)
        request_id = uuid.uuid4().hex
        present = request_text(messages, system)
        block = self.memory.context(query, episode=self.episode, request_id=request_id,
                                    present=present)
        out, new_system = messages, system
        if block is not None:
            from .inject import Injector
            injector = Injector(self.memory.store, token_budget=self.memory.token_budget,
                                per_read_max=self.memory.per_read_max,
                                placement=self.placement)
            out, new_system = injector.apply(block, messages, system=system)
        turn = Turn(request_id, out, block, messages)
        turn.system = new_system
        # Everything the request showed the model except the block, kept in
        # memory until end() reads the reply against it.
        turn.present = present
        self.turns.append(turn)
        return turn

    def end(self, turn, reply, finish_reason=None):
        """Record the model's tool calls, have the reply read for which
        injected memories it used, and capture the user's newest message.

        Only the user's words are captured. The reply is read -- for its tool
        calls, and by `MemorySystem.reply` for labels -- and never stored.
        Both run on the write queue.
        """
        message = normalize_reply(reply)
        turn.reply = message
        calls = tool_calls(message)
        for call_id, name, arguments in calls:
            if call_id:
                self.calls[call_id] = (name, arguments)
        if turn.block is not None and turn.request_id:
            present = getattr(turn, "present", None)
            if present is None:
                present = request_text(turn.original)
            self.memory.reply(turn.request_id, message_text(message.get("content")),
                              present=present, tool_args=[args for _, _, args in calls],
                              finish_reason=finish_reason)
        if self.capture:
            users = [m for m in turn.original
                     if isinstance(m, dict) and m.get("role") == "user"
                     and message_text(m.get("content")).strip()]
            if users:
                # The seq is the turn's words and how many identical turns the
                # transcript holds before it (capture.turn_seqs), not its
                # position: a client that resends the transcript captures each
                # turn once, and one that trims or edits its history still
                # captures every new turn.
                seqs = turn_seqs([message_text(m.get("content")) for m in users])
                self.memory.ingest_async([users[-1]], episode=self.episode,
                                         source=f"turn:{self.episode}", seqs=seqs[-1:])
        return message

    def tool_result(self, call_id, result, is_error=None, name=None, arguments=None):
        """Record a tool's result. Name and arguments default to the call the
        model made with this id."""
        known_name, known_args = self.calls.get(call_id, (None, None))
        return self.memory.record_tool(
            self.episode, call_id, name or known_name or "", arguments or known_args or {},
            result, is_error=is_error)

    def outcome(self, result, evidence="", data=None):
        return self.memory.outcome(self.episode, result, evidence=evidence, data=data)

    def send(self, messages, tools=None, run_tool=None, max_tool_rounds=8, **params):
        """One whole turn through the memory's backend.

        `run_tool(name, arguments)` returns the result text, or (text, is_error).
        Given one, tool calls are run, recorded and fed back until the model
        answers without calling a tool (at most `max_tool_rounds`). Without one,
        the reply's tool calls are returned to the caller.
        """
        backend = self.memory.backend
        if backend is None:
            raise RuntimeError("send() needs a backend: MemorySystem.open(..., backend=...)")
        messages = list(messages)
        for _ in range(max_tool_rounds + 1):
            turn = self.begin(messages, tools=tools)
            reply = self.end(turn, backend.generate(turn.messages, tools=tools, **params))
            calls = tool_calls(reply)
            if not calls or run_tool is None:
                return reply
            messages.append(reply)
            for call_id, name, arguments in calls:
                outcome = run_tool(name, arguments)
                if isinstance(outcome, tuple):
                    text, is_error = outcome[0], (outcome[1] if len(outcome) > 1 else None)
                else:
                    text, is_error = outcome, None
                text = text if isinstance(text, str) else str(text)
                self.tool_result(call_id, text, is_error=is_error, name=name,
                                 arguments=arguments)
                messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
        return reply
