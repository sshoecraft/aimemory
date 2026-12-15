"""MCP server wrapper for non-Python consumers.

Of 21 candidate consumers in the tree, ~71% are Python and import this library
in-process with no boundary at all. The remaining six -- four TypeScript, one
Go, one C++ -- are almost all MCP servers already, so speaking MCP is far
cheaper than standing up a bespoke HTTP API and a client for each language.

stdio JSON-RPC, stdlib only, no SDK dependency.

    aimemory-mcp --database ./memory.db --user steve

`memory_write` is called by the model on the other end of MCP, so what it
stores is the model's claim: it is attributed `agent` and rendered as such,
never as something the user said.
"""

import json
import sys

from . import embed
from .config import Config
from .inject import Injector
from .store import Cue, Store
from .text import secret_reason

PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "memory_recall",
        "description": (
            "Retrieve memories relevant to a query. Returns a bounded, "
            "deduplicated block plus the individual memories. Injection is "
            "budgeted -- check `withheld` and `note` to learn what was not shown."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to recall"},
                "subjects": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Exact subject keys, e.g. ['ticket:823']",
                },
                "limit": {"type": "integer", "default": 8},
                "session": {
                    "type": "string",
                    "description": "Session id; a memory is shown at most once per session",
                },
            },
        },
    },
    {
        "name": "memory_write",
        "description": (
            "Store a durable memory (recorded as the agent's, not the user's). "
            "Supply subject_type/subject_key/predicate "
            "for anything that can change -- a later write with the same triple "
            "supersedes this one rather than duplicating it."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "kind": {
                    "type": "string",
                    "enum": ["fact", "preference", "decision", "procedure"],
                    "default": "fact",
                },
                "expansion": {
                    "type": "string",
                    "description": "Alternate phrasings for retrieval, comma-separated",
                },
                "subject_type": {"type": "string"},
                "subject_key": {"type": "string"},
                "predicate": {"type": "string"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "memory_event",
        "description": (
            "Append an observation to the event log. Idempotent on (source, seq). "
            "Events are the durable record; assertions are derived from them."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string"},
                "subject_type": {"type": "string"},
                "subject_key": {"type": "string"},
                "data": {"type": "object"},
                "seq": {"type": "integer"},
                "source": {"type": "string"},
            },
            "required": ["kind"],
        },
    },
    {
        "name": "memory_history",
        "description": (
            "Show a memory's supersession chain and the events that support or "
            "contradict it. Superseded values are kept, so history stays queryable "
            "unless a memory was explicitly erased."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"memory_id": {"type": "integer"}},
            "required": ["memory_id"],
        },
    },
    {
        "name": "memory_stats",
        "description": "Counts by kind and status, plus store size.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class Server:
    def __init__(self, database, user_id, profile="hybrid", with_embedder=True):
        config = Config()
        embedder = embed.NullEmbedder()
        if with_embedder:
            embedder = embed.build(config.embed_model, config.embed_backend)
        self.store = Store(database, embedder=embedder)
        self.injector = Injector(self.store)
        self.user_id = user_id
        self.profile = profile if embedder.available else "fts"
        self.floor = config.relevance_floor

    # -- tools ------------------------------------------------------------

    def memory_recall(self, args):
        cue = Cue(
            text=args.get("query", ""),
            subjects=args.get("subjects"),
            limit=max(int(args.get("limit", 8)) * 5, 40),
        )
        profile = "keyed" if (cue.subjects and not cue.text) else self.profile
        found = self.store.recall(self.user_id, cue, profile=profile)

        if self.floor > 0 and profile in ("vector", "hybrid"):
            found = [m for m in found if m.cosine >= self.floor]

        self.injector.per_read_max = int(args.get("limit", 8))
        block = self.injector.build(found, session=args.get("session", ""))
        return {
            "block": block.text,
            "shown": block.shown,
            "withheld": block.withheld,
            "note": block.note,
            "memories": [
                {"id": m.id, "text": m.text, "kind": m.kind,
                 "attribution": m.attribution, "confidence": round(m.confidence, 3)}
                for m in block.memories
            ],
        }

    def memory_write(self, args):
        reason = secret_reason(f"{args.get('text', '')}\n{args.get('expansion', '')}")
        if reason:
            return {"refused": f"text holds a {reason}; credentials are never stored"}
        memory_id, superseded = self.store.add(
            self.user_id,
            args["text"],
            kind=args.get("kind", "fact"),
            attribution="agent",
            expansion=args.get("expansion", ""),
            subject_type=args.get("subject_type"),
            subject_key=args.get("subject_key"),
            predicate=args.get("predicate"),
            source="mcp",
        )
        return {"id": memory_id, "superseded": superseded}

    def memory_event(self, args):
        event_id = self.store.record_event(
            self.user_id,
            args["kind"],
            subject_type=args.get("subject_type"),
            subject_key=args.get("subject_key"),
            data=args.get("data"),
            seq=args.get("seq"),
            source=args.get("source", "mcp"),
        )
        return {"id": event_id}

    def memory_history(self, args):
        memory_id = int(args["memory_id"])
        chain = []
        current = memory_id
        seen = set()
        while current is not None and current not in seen:
            seen.add(current)
            # Only this server's identity: another identity's memory id is
            # not found, not shown.
            row = self.store.db.execute(
                "SELECT id, text, status, created_at, valid_from, valid_to, "
                "superseded_by, seen_count, confidence FROM memories WHERE id=? AND user_id=?",
                (current, self.user_id),
            ).fetchone()
            if row is None:
                break
            chain.append(dict(row))
            current = row["superseded_by"]
        evidence = self.store.evidence_for(memory_id, user_id=self.user_id) if chain else []
        return {"chain": chain, "evidence": evidence}

    def memory_stats(self, args):
        rows = self.store.db.execute(
            "SELECT kind, status, COUNT(*) AS n FROM memories WHERE user_id=? "
            "GROUP BY kind, status", (self.user_id,)).fetchall()
        events = self.store.db.execute(
            "SELECT COUNT(*) AS n FROM events WHERE user_id=?", (self.user_id,)
        ).fetchone()["n"]
        return {
            "by_kind_status": [dict(r) for r in rows],
            "events": events,
            "database": self.store.database,
            "embedder": self.store.embedder.name,
        }

    # -- JSON-RPC ---------------------------------------------------------

    def dispatch(self, message):
        method = message.get("method")
        request_id = message.get("id")

        if method == "initialize":
            return self.reply(request_id, {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "aimemory", "version": __import__(
                    "aimemory").__version__},
            })

        if method in ("notifications/initialized", "initialized"):
            return None

        if method == "tools/list":
            return self.reply(request_id, {"tools": TOOLS})

        if method == "tools/call":
            params = message.get("params") or {}
            name = params.get("name")
            handler = getattr(self, name, None)
            if handler is None or not any(t["name"] == name for t in TOOLS):
                return self.error(request_id, -32601, f"unknown tool {name}")
            try:
                result = handler(params.get("arguments") or {})
            except Exception as exc:
                return self.reply(request_id, {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                })
            return self.reply(request_id, {
                "content": [{"type": "text", "text": json.dumps(result, indent=2)}]
            })

        if request_id is None:
            return None
        return self.error(request_id, -32601, f"unknown method {method}")

    @staticmethod
    def reply(request_id, result):
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    @staticmethod
    def error(request_id, code, message):
        return {"jsonrpc": "2.0", "id": request_id,
                "error": {"code": code, "message": message}}

    def serve(self, stream_in=None, stream_out=None):
        stream_in = stream_in or sys.stdin
        stream_out = stream_out or sys.stdout
        for line in stream_in:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                continue
            response = self.dispatch(message)
            if response is not None:
                stream_out.write(json.dumps(response) + "\n")
                stream_out.flush()


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="aimemory MCP server")
    parser.add_argument("--database", default="aimemory.db")
    parser.add_argument("--user", default="default")
    parser.add_argument("--profile", default="hybrid")
    parser.add_argument("--no-embedder", action="store_true")
    args = parser.parse_args(argv)

    Server(args.database, args.user, args.profile,
           with_embedder=not args.no_embedder).serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
