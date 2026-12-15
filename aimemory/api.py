"""The interface other projects program against.

`MemorySystem` binds one identity to one database. It is a binding over the
layers, not a new layer: `memory.store` is a real `Store`, and `Store`, `Cue`,
`Injector` and the producers stay public for consumers that need the parts.

What it gets right so a consumer does not have to:

- **the read path** -- floor, pinned pass, reranker, exploration -- is
  `recall.build_block`, the same code the proxy runs.
- **the write path** runs on a background worker (`WriteQueue`), so a request
  never waits on a write, and captures run in the order they were queued. The
  queue is not the only writer -- `remember()` runs on the caller's thread,
  and other handles and processes share the file -- so writes are serialized
  by SQLite transactions: `Store.add` is one BEGIN IMMEDIATE transaction. A
  full queue makes a write wait up to `Config.write_timeout`; one still not
  queued is counted and logged, never dropped silently, and a queue this
  handle owns is drained when the interpreter exits.
- **the learning loop**: every request is recorded with what it was shown
  and the reranker's features; the model's reply (`reply()`, read and never
  stored) or the app (`feedback()`) labels which injected memories were used;
  labels update per-memory counters and, every few dozen labelled requests,
  retrain the reranker, which serves only once it beats similarity order on
  held-out requests. All of it on the write queue.
- **the thread rule**: sqlite connections belong to the thread that opened
  them. `for_thread()` gives a worker its own handle sharing the embedder.

Stability: names exported from the `aimemory` package root are the supported
surface and follow semver. See docs/interface.md.
"""

import atexit
import os
import random
import time
import uuid

from . import capture, ledger, rerank
from . import gate as gatelib
from . import text as textutil
from .config import Config
from .inject import Injector
from .producers import OutcomeRules
from .recall import build_block
from .store import Store, split_entity


class Written:
    """What a write did. `superseded_id` is set when it replaced a live row."""

    def __init__(self, id, superseded_id=None):
        self.id = id
        self.superseded_id = superseded_id

    @property
    def superseded(self):
        return self.superseded_id is not None

    def __repr__(self):
        tail = f" superseded={self.superseded_id}" if self.superseded_id else ""
        return f"<Written {self.id}{tail}>"


class SingleStore:
    """One store, wearing the identity-registry protocol `build_block` expects."""

    def __init__(self, store, profile="hybrid"):
        self.target = store
        self.profile = profile

    def store(self, identity):
        return self.target

    def injector(self, identity, token_budget, per_read_max):
        return Injector(self.target, token_budget=token_budget, per_read_max=per_read_max)


class MemorySystem:
    """One identity's memory, over one database file.

        memory = MemorySystem.open("./memory.db", identity="steve")
        conv = memory.conversation()
        turn = conv.begin(messages)            # memory injected into turn.messages
        reply = my_model(turn.messages)
        conv.end(turn, reply)                  # the user's turn is captured
        conv.outcome("success")                # what was injected gets the credit

    `identity` is the tenant key. Two identities in one file do not see each
    other's memories, but a boundary that has to HOLD is a separate file
    (`for_identity(name, database=...)`): the injection record and a few
    lookups by id are not tenant-filtered.
    """

    def __init__(self, store, identity="default", project="", profile="hybrid",
                 config=None, token_budget=None, per_read_max=None,
                 relevance_floor=None, pinned_budget=None, session="",
                 backend=None, outcome_rules=None, background=True, extractor=None,
                 queue_owner=None, rng=None):
        self.config = config or Config()
        self.store = store
        self.identity = identity
        self.project = project
        self.token_budget = self.config.token_budget if token_budget is None else token_budget
        self.per_read_max = self.config.inject_max if per_read_max is None else per_read_max
        self.relevance_floor = (self.config.relevance_floor
                                if relevance_floor is None else relevance_floor)
        self.pinned_budget = (self.config.pinned_budget
                              if pinned_budget is None else pinned_budget)
        self.session = session
        self.backend = backend
        if outcome_rules is not None and not isinstance(outcome_rules, OutcomeRules):
            outcome_rules = OutcomeRules(outcome_rules)
        self.outcome_rules = outcome_rules
        self.rng = rng or random.Random()

        if profile in ("vector", "hybrid") and not store.embedder.available:
            profile = "fts"
        self.profile = profile
        self.binding = SingleStore(store, profile)

        self.policy = None
        self.policy_key = None
        self.relevance_gate = None
        self.gate_key = None
        self.extractor = extractor
        self.extractor_checked = extractor is not None
        self.background = background

        # The write queue belongs to the handle that created it; handles made
        # for other threads share their owner's.
        self.owns_writes = False
        if queue_owner is not None:
            self.writes = queue_owner.writes
        elif background is False:
            self.writes = None
        else:
            from .background import WriteQueue
            self.writes = WriteQueue(self.worker_context, thread=(background != "pump"),
                                     timeout=self.config.write_timeout)
            self.owns_writes = True
            # Queued writes are user turns not yet stored, and the worker is a
            # daemon thread the interpreter kills on exit: a process that ends
            # without close() lost them. close() unregisters this.
            atexit.register(self.finish_writes)

    # -- construction --------------------------------------------------------

    @classmethod
    def open(cls, database=None, identity="default", embedder=None,
             config=None, project="", profile=None, token_budget=None,
             per_read_max=None, relevance_floor=None, pinned_budget=None,
             session="", with_embedder=True, busy_timeout_ms=None,
             backend=None, outcome_rules=None, background=True, extractor=None, rng=None):
        """Open (creating and migrating if needed) a database and bind to it.

        `background`: True runs writes on a worker thread; "pump" queues them
        until `pump_writes()` (for an app whose model context is not
        thread-safe); False runs them inline. `backend` is the app's own model,
        used only by `Conversation.send()`.
        """
        config = config or Config()
        database = database or config.database
        profile = profile or config.retrieval_mode

        if embedder is None:
            from . import embed
            embedder = (embed.build(config.embed_model, config.embed_backend)
                        if with_embedder else embed.NullEmbedder())

        parent = os.path.dirname(os.path.abspath(database))
        if parent:
            os.makedirs(parent, exist_ok=True)

        kwargs = {"embedder": embedder}
        if busy_timeout_ms is not None:
            kwargs["busy_timeout_ms"] = busy_timeout_ms

        return cls(Store(database, **kwargs), identity=identity, project=project,
                   profile=profile, config=config, token_budget=token_budget,
                   per_read_max=per_read_max, relevance_floor=relevance_floor,
                   pinned_budget=pinned_budget, session=session, backend=backend,
                   outcome_rules=outcome_rules, background=background,
                   extractor=extractor, rng=rng)

    def clone(self, store=None, identity=None, queue_owner=None, background=None):
        return MemorySystem(
            store or self.store, identity=identity or self.identity, project=self.project,
            profile=self.profile, config=self.config, token_budget=self.token_budget,
            per_read_max=self.per_read_max, relevance_floor=self.relevance_floor,
            pinned_budget=self.pinned_budget, session=self.session, backend=self.backend,
            outcome_rules=self.outcome_rules,
            background=self.background if background is None else background,
            extractor=self.extractor, queue_owner=queue_owner)

    def worker_context(self):
        """A handle for the write queue's thread: its own connection, the same
        embedder, no queue of its own (its writes run inline)."""
        handle = self.clone(store=Store(self.store.database, embedder=self.store.embedder),
                            background=False)
        handle.close_context = handle.store.close
        return handle

    def for_thread(self):
        """A handle on the same database for the calling thread, sharing this
        handle's embedder and write queue."""
        return self.clone(store=Store(self.store.database, embedder=self.store.embedder),
                          queue_owner=self)

    def for_identity(self, identity, database=None):
        """Another identity. Same file unless `database` says otherwise."""
        if database is None:
            return self.clone(identity=identity)
        return MemorySystem.open(
            database, identity=identity, embedder=self.store.embedder, config=self.config,
            project=self.project, profile=self.profile, token_budget=self.token_budget,
            per_read_max=self.per_read_max, relevance_floor=self.relevance_floor,
            pinned_budget=self.pinned_budget, backend=self.backend,
            outcome_rules=self.outcome_rules, background=self.background)

    # -- pieces --------------------------------------------------------------

    def reranker(self):
        """The promoted reranker serving this identity, or None (similarity
        order): the database's own under the "database" rerank scope, the
        identity's under "identity".

        Reloaded only when the file changed under another connection (PRAGMA
        data_version) or this process promoted one (`rerank.generation`), and
        then only if the active model is a different row."""
        if not self.config.learn:
            return None
        owner = rerank.owner(self.config.rerank_scope, self.identity)
        key = (self.store.db.execute("PRAGMA data_version").fetchone()[0],
               rerank.generation(self.store.database, owner), owner)
        if key != self.policy_key:
            self.policy_key = key
            row = rerank.active_row(self.store.db, owner)
            current = row["id"] if row else None
            if current != (self.policy.model_id if self.policy else None):
                self.policy = rerank.load_active(self.store.db, owner)
        return self.policy

    def gate(self):
        """The promoted relevance gate for this identity (the database's under
        the "database" rerank scope), or None. Reloaded on the same signals
        as the reranker."""
        if not (self.config.learn and self.config.gate):
            return None
        owner = rerank.owner(self.config.rerank_scope, self.identity)
        key = (self.store.db.execute("PRAGMA data_version").fetchone()[0],
               rerank.generation(self.store.database, gatelib.KIND + ":" + owner), owner)
        if key != self.gate_key:
            self.gate_key = key
            row = gatelib.active_row(self.store.db, owner)
            current = row["id"] if row else None
            if current != (self.relevance_gate.model_id if self.relevance_gate else None):
                self.relevance_gate = gatelib.load_active(self.store.db, owner)
        return self.relevance_gate

    def get_extractor(self):
        """The extractor client, or None. Looked up once per handle."""
        if not self.extractor_checked:
            self.extractor_checked = True
            if self.config.use_extractor:
                from .extractor.client import ExtractorClient
                self.extractor = ExtractorClient.discover(self.config)
        return self.extractor

    def run(self, job, *args, **kwargs):
        """Run a write job: on the queue when there is one, inline otherwise."""
        if self.writes is None:
            job(self, *args, **kwargs)
            return True
        if getattr(self.writes, "multi_identity", False):
            # A queue shared by many identities (the proxy's): the job runs
            # against the worker's own handle for this identity.
            return self.writes.submit(dispatch_identity, self.identity, job, args, kwargs)
        return self.writes.submit(job, *args, **kwargs)

    # -- write ---------------------------------------------------------------

    def remember(self, text, kind="fact", key=None, expansion="", source="",
                 attribution="user", subject=None, predicate=None, object=None,
                 valid_from=None, valid_to=None, event_id=None, position=None,
                 project=None, observed_at=None):
        """Store a fact this code already knows to be true.

        `observed_at` (epoch seconds, default now) is when it was said or
        observed, for code writing it later: a backfill of old chat, a line
        carrying its packet's time. It is the time the block shows. Writes may
        arrive in any order; a keyed value observed before the live one is
        kept as history and never replaces it (`Store.add`).

        The code-written path: the caller is the authority. `attribution` must
        be one of `aimemory.ATTRIBUTIONS`; anything else raises rather than
        being stored under a label that renders as the user's own words.
        `key` (or a subject/predicate pair) is what makes a restated value
        supersede the old one. `expansion`, if given, is indexed with the text:
        phrasings a future question would use.

        Text holding a credential raises ValueError, as capture refuses it: a
        stored secret is re-injected into every prompt that retrieves it.
        """
        reason = textutil.secret_reason(f"{text}\n{expansion or ''}")
        if reason:
            raise ValueError(f"refused to remember a {reason}")
        subject_type, subject_key = split_entity(subject)
        object_type, object_key = split_entity(object)
        memory_id, superseded = self.store.add(
            self.identity, text, kind=kind, attribution=attribution, key=key,
            project=self.project if project is None else project,
            source=source, expansion=expansion,
            subject_type=subject_type, subject_key=subject_key,
            predicate=predicate, object_type=object_type, object_key=object_key,
            valid_from=valid_from, valid_to=valid_to, event_id=event_id,
            position=position, observed_at=observed_at)
        return Written(memory_id, superseded)

    def observe(self, kind, subject=None, data=None, seq=None, source="",
                position=None, observed_at=None, project=None):
        """Append an observation to the event log. Returns the event id.
        Idempotent on `(source, seq)`."""
        subject_type, subject_key = split_entity(subject)
        return self.store.record_event(
            self.identity, kind, subject_type=subject_type, subject_key=subject_key,
            data=data, position=position, observed_at=observed_at, seq=seq,
            source=source, project=self.project if project is None else project)

    def produce(self, producer, payload, source=""):
        """Run a `Producer` over an event for this identity."""
        return producer.produce(self.store, self.identity, payload,
                                project=self.project, source=source)

    def ingest(self, turns, source="", episode=None, seq_start=None, seqs=None):
        """Capture a conversation's user turns, now, on this thread.

        `turns` is a list of `(role, content)` or message dicts. Only user turns
        are read; each goes to the event log verbatim and into memories (the
        extractor's kept spans if a daemon is reachable, otherwise chunks).
        Secrets are refused. With `source` and `seq_start`, a resent transcript
        captures each turn once: a turn is known by its words and how many
        identical turns precede it, not by its position, so a trimmed or
        edited transcript still captures every new turn. `seqs` (from
        `capture.turn_seqs` over the whole transcript) is for passing only some
        of its turns. Returns a `Captured`.
        """
        return capture.capture_turns(
            self.store, self.identity, turns, self.config, project=self.project,
            source=source, episode=episode, seq_start=seq_start,
            extractor=self.get_extractor(), seqs=seqs)

    def ingest_async(self, turns, source="", episode=None, seq_start=None, seqs=None):
        """`ingest` on the write queue. Returns False if the queue dropped it
        (it was full for `Config.write_timeout` seconds; logged)."""
        turns = [dict(t) if isinstance(t, dict) else tuple(t) for t in turns]
        return self.run(ingest_job, turns, source, episode, seq_start,
                        None if seqs is None else list(seqs))

    def revoke(self, memory_id):
        """Retire a memory without deleting it. Returns True if a row changed.
        `rederive` leaves revoked text out."""
        return self.store.set_status(self.identity, memory_id, "revoked")

    def erase(self, memory_id):
        """Delete a memory for good, its words in the event log included
        (`Store.erase`). Returns True if this identity had it."""
        return self.store.erase(self.identity, memory_id)

    def wipe(self, events=False):
        """Delete this identity's memories and request record; with `events`,
        its event log, outcomes and learning record too. Other identities in
        the file are untouched. Returns how many memories were deleted."""
        return self.store.wipe(self.identity, events=events)

    def prune(self):
        """Delete the file's request record older than `Config.retain_days`
        (`Store.prune`). The write queue runs this once a day by itself.
        Returns {table: rows deleted}, or {} with retention off."""
        if self.config.retain_days <= 0:
            return {}
        return self.store.prune(self.config.retain_days, keep_labelled=self.config.learn_window)

    def rederive(self):
        """Rebuild captured memories from the event log with the current
        capture method (e.g. after an extractor becomes available)."""
        return capture.rederive(self.store, self.identity, self.config,
                                extractor=self.get_extractor(), project=self.project)

    # -- the learning loop ---------------------------------------------------

    def episode(self):
        """A fresh episode id, for apps that have none of their own."""
        return uuid.uuid4().hex

    def conversation(self, episode=None, placement="block", capture=True):
        from .conversation import Conversation
        return Conversation(self, episode=episode, placement=placement, capture=capture)

    def record_tool(self, episode, call_id, name, arguments, result, is_error=None):
        """Record a tool call's result as an observed event. Idempotent on the
        call id. An explicit error -- or an OutcomeRules verdict -- becomes an
        outcome for the episode. Returns the outcome recorded, or None."""
        event_id, verdict, new = capture.record_tool(
            self.store, self.identity, episode, call_id, name, arguments, result,
            is_error=is_error, rules=self.outcome_rules, project=self.project)
        if new and verdict:
            self.outcome(episode, verdict, evidence=f"tool {name} ({call_id})",
                         origin="tool", event_id=event_id)
        return verdict if new else None

    def outcome(self, episode, result, evidence="", data=None, origin="app",
                request_id=None, event_id=None):
        """Record what happened in an episode: 'success' or 'failure'.

        Code decides this -- a test that passed, a goal whose condition held, a
        fill. It is logged against the episode (and its injections), and on
        success the episode's tool sequence is kept as a procedure, on the
        write queue. An outcome is not a per-memory label: a whole episode's
        result credited to every memory in it taught the old scorer task
        difficulty, not usefulness. Returns the outcome id.
        """
        if not episode and request_id:
            episode = self.store.episode_of_request(self.identity, request_id)
        if not episode:
            raise ValueError("an outcome needs an episode (or a request id that has one)")
        if event_id is None:
            event_id = self.store.record_event(
                self.identity, "outcome",
                data={"episode": episode, "result": result, "evidence": evidence,
                      "origin": origin, "data": data or {}},
                project=self.project)
        outcome_id = self.store.record_outcome(
            self.identity, episode, result, evidence=evidence, origin=origin,
            request_id=request_id, event_id=event_id)
        self.run(outcome_job, episode, result, event_id)
        return outcome_id

    def reply(self, request_id, text, present="", tool_args=None, finish_reason=None):
        """Label which injected memories the model's reply used.

        The reply is READ, on the write queue, by `used.detect` -- distinctive
        words of each injected memory that appear in the reply text or its
        tool-call arguments and not anywhere else in the request (`present`:
        system prompt and messages, the block excluded) -- and discarded. Only
        the labels are stored. `tool_args`: the decoded arguments of the
        reply's tool calls. Returns False if the queue refused the job.
        """
        if not request_id or not self.config.learn:
            return False
        return self.run(reply_job, request_id, text or "", present or "",
                        list(tool_args or []), finish_reason)

    def feedback(self, request_id, used=(), unused=(), weight=1.0):
        """The app's own word on which injected memories were used: a ticket id
        it was shown that it then acted on, a fact the user confirmed. Labels
        given here take precedence over what `reply` read for the same memory.
        Returns False if the queue refused the job."""
        if not request_id or not self.config.learn:
            return False
        return self.run(feedback_job, request_id, [int(m) for m in used],
                        [int(m) for m in unused], float(weight))

    def clear_suspect(self, memory_id):
        """Clear the old counting stage's flag (nothing sets it any more)."""
        return self.store.clear_suspect(self.identity, memory_id)

    def suspects(self):
        return self.store.suspects(self.identity)

    def models(self):
        """Every version of the reranker serving this identity: status, its
        held-out check, when promoted."""
        rows = self.store.db.execute(
            "SELECT id, stage, version, n_examples, created_at, promoted_at, status, metrics "
            "FROM models WHERE user_id=? AND kind=? ORDER BY version",
            (rerank.owner(self.config.rerank_scope, self.identity), rerank.KIND)).fetchall()
        return [dict(r) for r in rows]

    def rollback_model(self):
        """Retire the reranker in use; the previous one (or similarity order)
        serves. Under the "database" scope that is every identity's model.
        Returns 'reranker' or 'similarity'."""
        owner = rerank.owner(self.config.rerank_scope, self.identity)
        stage = rerank.rollback(self.store.db, owner)
        rerank.bump_generation(self.store.database, owner)
        return stage

    def retrain(self):
        """Run a reranker retrain now, on this thread. Returns its report."""
        return retrain_now(self)

    def pump_writes(self, max_items=None):
        """Run queued writes now (background="pump" handles). Returns how many."""
        if self.writes is None:
            return 0
        return self.writes.pump(max_items)

    def drain(self, timeout=60.0):
        """Wait for queued writes to finish. For tests, tools and shutdown."""
        return True if self.writes is None else self.writes.drain(timeout)

    # -- read ----------------------------------------------------------------

    def recall(self, text="", subjects=None, kinds=None, near=None, at=None,
               limit=None, bridge=False, floor=None):
        """Ranked memories for a cue. No model, no floor by default."""
        from .store import Cue

        cue = Cue(text=text, subjects=subjects, near=near, kinds=kinds, at=at,
                  limit=limit or max(self.per_read_max * 5, self.config.over_fetch),
                  session=self.session)
        found = self.store.recall(self.identity, cue, profile=self.profile,
                                  project=self.project or None)
        if floor and self.profile in ("vector", "hybrid"):
            found = [m for m in found if m.cosine >= floor]
        if bridge:
            found = found + self.store.bridge(self.identity, found[:self.per_read_max],
                                              project=self.project or None)
        return found

    def context(self, text="", token_budget=None, per_read_max=None, floor=None,
                pinned_budget=None, episode=None, request_id=None, present="",
                record=True, mentions=None, mention_exempt_kinds=()):
        """A bounded memory block for this query, or None.

        Returns None -- not an empty block -- when nothing qualifies, so `if
        block:` is the whole "should I inject anything" test. `present` is the
        text the request already carries (system prompt and messages); a
        memory it contains is not injected.

        The request is recorded (what it was shown, under `block.request_id`)
        so `reply()` or `feedback()` can label it later; with `episode` an
        outcome can be credited to it as well. `record=False` writes nothing
        and does not explore: a look at what would be injected.

        `mentions` (strings) keeps only candidates that name one of them as a
        whole word, case ignored -- an agent reading one stock gets memories
        about that stock, not the other tickers a bare symbol's embedding is
        close to. Kinds in `mention_exempt_kinds` pass regardless, and pinned
        rows are not affected. It applies before anything is recorded, so a
        memory it drops is never labelled.
        """
        return build_block(
            self.binding, self.identity, text,
            per_read_max if per_read_max is not None else self.per_read_max,
            token_budget if token_budget is not None else self.token_budget,
            floor if floor is not None else self.relevance_floor,
            pinned_budget if pinned_budget is not None else self.pinned_budget,
            policy=self.reranker(), explore=self.config.explore,
            depth=self.config.rerank_depth, holdback=self.config.holdback, rng=self.rng,
            episode=episode, request_id=request_id, present=present, record=record,
            learning=self.config.learn, half_life_days=self.config.half_life_days,
            interleave=self.config.interleave, gate=self.gate(),
            gate_explore=self.config.gate_explore, mentions=mentions,
            mention_exempt_kinds=mention_exempt_kinds)

    def prompt(self, text=""):
        """`context()` as a string. Empty when there is nothing to inject."""
        block = self.context(text)
        return block.text if block else ""

    def apply(self, messages, query=None, system=None, placement="block", episode=None):
        """Attach a memory block to a message list. Returns (messages, system).

        `placement='block'` postfixes onto the last user message, keeping
        everything before it a valid cache prefix; `placement='system'` appends
        to the system prompt. `query` overrides what is searched with; by
        default the newest user message, or for a long one its parts not
        already stored (`recall.query_text`).
        """
        if query is None:
            query = ""
            for message in reversed(messages):
                if message.get("role") == "user":
                    query = capture.message_text(message.get("content"))
                    break
            from .recall import query_text
            query = query_text(self.store, self.identity, query, self.config.query_max_chars)
        block = self.context(query, episode=episode,
                             present=capture.request_text(messages, system))
        if block is None:
            return messages, system
        injector = Injector(self.store, token_budget=self.token_budget,
                            per_read_max=self.per_read_max, placement=placement)
        return injector.apply(block, messages, system=system)

    def pinned(self, limit=None):
        return self.store.pinned(self.identity, limit=limit or self.per_read_max,
                                 project=self.project or None)

    def all(self):
        """Every live memory for this identity, oldest first."""
        return self.store.all_live(self.identity)

    def evidence(self, memory_id):
        return self.store.evidence_for(memory_id, user_id=self.identity)

    def events(self, since=None, limit=20, kind=None):
        return self.store.recent_events(self.identity, since=since, limit=limit, kind=kind)

    def stats(self):
        rows = self.store.db.execute(
            "SELECT kind, status, COUNT(*) AS n FROM memories WHERE user_id=? "
            "GROUP BY kind, status", (self.identity,)).fetchall()
        one = lambda sql: self.store.db.execute(sql, (self.identity,)).fetchone()["n"]
        extractor = self.get_extractor()
        return {
            "identity": self.identity,
            "database": self.store.database,
            "embedder": self.store.embedder.name,
            "profile": self.profile,
            "live": sum(r["n"] for r in rows if r["status"] == "live"),
            "by_kind_status": [dict(r) for r in rows],
            "events": one("SELECT COUNT(*) AS n FROM events WHERE user_id=?"),
            "outcomes": one("SELECT COUNT(*) AS n FROM outcomes WHERE user_id=?"),
            "suspects": one("SELECT COUNT(*) AS n FROM memories WHERE user_id=? "
                            "AND status='live' AND suspect=1"),
            "learning": self.learning_stats(),
            "extractor": extractor.describe() if extractor else "none",
            "writes": self.writes.stats() if self.writes else {"threaded": False},
        }

    def learning_stats(self):
        """Always the same keys. `stage`: off | similarity | reranker.
        `labelled_requests`, `labels` and `used_rate` are this identity's;
        `scope`, `trained_on`, `retrains`, `promotions`, `since_retrain` and
        `last_retrain` belong to whoever's model serves it (the database's
        under the "database" scope)."""
        owner = rerank.owner(self.config.rerank_scope, self.identity)
        state = ledger.state(self.store.db, self.identity)
        model_state = state if owner == self.identity else ledger.state(self.store.db, owner)
        policy = self.reranker()
        gate = self.gate()
        promotions = self.store.db.execute(
            "SELECT COUNT(*) AS n FROM models WHERE user_id=? AND kind=? "
            "AND promoted_at IS NOT NULL", (owner, rerank.KIND)).fetchone()["n"]
        guard_wins, guard_losses = ledger.guard_counts(self.store.db, policy.model_id) \
            if policy is not None else (0, 0)
        last = None
        if model_state["last_report"]:
            import json
            try:
                last = json.loads(model_state["last_report"])
            except ValueError:
                last = model_state["last_report"]
        return {
            "stage": "off" if not self.config.learn else
                     ("reranker" if policy is not None else "similarity"),
            "scope": self.config.rerank_scope,
            "model_version": policy.version if policy is not None else None,
            "labelled_requests": state["labelled_requests"],
            "labels": state["labelled"],
            "used_rate": round(state["used"] / state["labelled"], 4)
                         if state["labelled"] else None,
            "trained_on": model_state["labelled_requests"],
            "retrains": model_state["retrains"],
            "promotions": promotions,
            "since_retrain": model_state["since_retrain"],
            "last_retrain": last,
            # The serving model's interleaved requests: how many its own
            # picks won, and how many similarity order's did.
            "guard_wins": guard_wins,
            "guard_losses": guard_losses,
            # The relevance gate serving this identity, if one is promoted.
            "gate_version": gate.version if gate is not None else None,
            "gate_threshold": round(gate.threshold, 4) if gate is not None else None,
        }

    # -- lifecycle -------------------------------------------------------------

    def finish_writes(self, timeout=30.0):
        """Run every queued write and stop the worker, when this handle owns
        the queue. close() calls it; so does the interpreter at exit for a
        handle that was never closed."""
        if self.owns_writes:
            self.writes.drain(timeout=timeout)
            self.writes.stop()

    def close(self):
        """Finish queued writes (if this handle owns the queue) and close."""
        if self.owns_writes:
            atexit.unregister(self.finish_writes)
        self.finish_writes()
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        return f"<MemorySystem {self.identity} {self.store.database} profile={self.profile}>"


# -- write-queue jobs (run with a worker-thread handle as `ctx`) ---------------

#: Seconds between automatic prunes of one database file.
PRUNE_EVERY = 86400.0


def maybe_prune(ctx):
    """Prune the file's request record when a day has passed since the last
    prune. One indexed read when it has not."""
    if ctx.config.retain_days > 0 and time.time() - ctx.store.pruned_at() >= PRUNE_EVERY:
        ctx.prune()


def ingest_job(ctx, turns, source, episode, seq_start, seqs=None):
    ctx.ingest(turns, source=source, episode=episode, seq_start=seq_start, seqs=seqs)
    maybe_prune(ctx)


def outcome_job(ctx, episode, result, event_id):
    """After an outcome: on success, the episode's procedure."""
    if result == "success" and ctx.config.procedures:
        capture.store_procedure(ctx.store, ctx.identity, episode, ctx.config,
                                outcome_event=event_id, project=ctx.project)


def reply_job(ctx, request_id, text, present, tool_args, finish_reason):
    """Read a reply for which injected memories it used; store the labels."""
    from . import terms, used

    memories = ctx.store.injected(ctx.identity, request_id)
    if not memories:
        return
    termstats = terms.stats_for(ctx.store, ctx.identity)
    labels = used.detect(memories, text, present, termstats, tool_args=tool_args,
                         finish_reason=finish_reason)
    learn_from(ctx, request_id, labels, "used")


def feedback_job(ctx, request_id, used_ids, unused_ids, weight):
    from .used import Label

    shown = {m.id for m in ctx.store.injected(ctx.identity, request_id)}
    labels = [Label(m, 1, weight) for m in used_ids if m in shown] + \
             [Label(m, 0, weight) for m in unused_ids if m in shown]
    learn_from(ctx, request_id, labels, "feedback")


def learn_from(ctx, request_id, labels, source):
    """Store labels, update the counters, and retrain when enough new labelled
    requests have arrived."""
    if not labels:
        return
    owner = rerank.owner(ctx.config.rerank_scope, ctx.identity)
    now = time.time()
    with ctx.store.write_transaction():
        stored = ledger.add_labels(ctx.store.db, ctx.identity, request_id, labels, source,
                                   now, ctx.config.half_life_days, also=owner)
        compared = ledger.score_interleaving(ctx.store.db, ctx.identity, request_id, owner,
                                             now) if stored else None
    if not stored:
        return
    if compared is not None:
        guard(ctx, owner, compared)
    state = ledger.state(ctx.store.db, owner)
    if state["since_retrain"] >= ctx.config.learn_retrain_labels and \
            state["labelled_requests"] >= ctx.config.rerank_min_labelled:
        retrain_now(ctx)
        if ctx.config.gate and state["labelled_requests"] >= ctx.config.gate_min_labelled:
            retrain_gate(ctx)
    maybe_prune(ctx)


def guard(ctx, owner, policy_id):
    """The ongoing check on a promoted reranker: on its interleaved requests,
    if similarity order's picks were used more often than the policy's, by
    the same sign test that promoted it, over at least
    `rerank.GUARD_MIN_REQUESTS` decided requests, the policy is rolled back
    (to the previous model, or similarity order). A promotion was judged on
    labels similarity order chose; this is judged on what the policy itself
    put in front of the model."""
    active = rerank.active_row(ctx.store.db, owner)
    if active is None or active["id"] != policy_id:
        return None
    wins, losses = ledger.guard_counts(ctx.store.db, policy_id)
    if wins + losses < rerank.GUARD_MIN_REQUESTS or not rerank.sign_test(losses, wins):
        return None
    stage = rerank.rollback(ctx.store.db, owner)
    rerank.bump_generation(ctx.store.database, owner)
    ledger.note_retrain(ctx.store.db, owner, {
        "rolled_back": policy_id, "reason": f"interleaved requests: similarity order's picks "
        f"used more on {losses}, the model's on {wins}", "stage": stage}, time.time())
    ctx.store.db.commit()
    return stage


def retrain_now(ctx):
    """One retrain of the model serving this identity -- on every identity's
    labelled requests under the "database" scope, its own under "identity";
    promotes only on a passed held-out check. Returns the report."""
    owner = rerank.owner(ctx.config.rerank_scope, ctx.identity)
    report = rerank.train(ctx.store.db, owner, window=ctx.config.learn_window,
                          min_labelled=ctx.config.rerank_min_labelled,
                          l2=ctx.config.rerank_l2,
                          incumbent=rerank.load_active(ctx.store.db, owner))
    if report.get("promoted"):
        rerank.bump_generation(ctx.store.database, owner)
    return report


def retrain_gate(ctx):
    """One retrain of the relevance gate serving this identity, on the same
    labelled requests the reranker reads. Returns the report."""
    owner = rerank.owner(ctx.config.rerank_scope, ctx.identity)
    report = gatelib.train(ctx.store.db, owner,
                           user_id=None if owner == rerank.SHARED else ctx.identity,
                           window=ctx.config.learn_window,
                           min_labelled=ctx.config.gate_min_labelled,
                           budget=ctx.config.gate_budget)
    if report.get("promoted"):
        rerank.bump_generation(ctx.store.database, gatelib.KIND + ":" + owner)
    return report


def dispatch_identity(identities, identity, job, args, kwargs):
    job(identities.memory(identity, inline=True), *args, **kwargs)


def open_memory(database=None, identity="default", **kwargs):
    """Module-level shorthand for `MemorySystem.open`."""
    return MemorySystem.open(database, identity=identity, **kwargs)


__all__ = ["MemorySystem", "Written", "open_memory"]
