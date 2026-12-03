#!/usr/bin/env python3
"""Inspect one identity's memory: what is stored, what the learning loop has
recorded about it, and what a query would inject.

    python3 tools/show_memory.py ~/.aimemory/aitrader.db                 # live memories
    python3 tools/show_memory.py DB --models                              # reranker versions
    python3 tools/show_memory.py DB --query "how do we deploy?"           # the block
    python3 tools/show_memory.py DB --events tool_result                  # the event log

The identity defaults to the database's file name (the proxy's layout).
Each memory line carries its decayed counters: shown, labelled, used.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from aimemory import Config, MemorySystem, ledger  # noqa: E402
from aimemory.inject import describe  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("database")
    parser.add_argument("--identity", default="")
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--query", default="")
    parser.add_argument("--events", default="", help="event kind to list")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--no-embedder", action="store_true")
    args = parser.parse_args(argv)

    if not os.path.isfile(args.database):
        print(f"{args.database}: no such database", file=sys.stderr)
        return 1
    identity = args.identity or os.path.splitext(os.path.basename(args.database))[0]
    config = Config()
    config.use_extractor = False
    config.explore = 0.0
    memory = MemorySystem.open(args.database, identity=identity, config=config,
                               background=False, with_embedder=not args.no_embedder)

    if args.models:
        for row in memory.models():
            print(json.dumps(row, default=str))
    elif args.events:
        for event in memory.events(kind=args.events, limit=args.limit):
            print(json.dumps(event, default=str))
    elif args.query:
        block = memory.context(args.query, record=False)
        if block is None:
            print("(nothing would be injected)")
        else:
            for row in block.memories:
                print(f"cos={row.cosine:.3f} {describe(row)}")
            print()
            print(block.text)
    else:
        rows = memory.all()[-args.limit:]
        counts = ledger.stats_for(memory.store.db, [r.id for r in rows], time.time(),
                                  config.half_life_days)
        for row in rows:
            shown, labelled, used, missed = counts.get(row.id, (0.0, 0.0, 0.0, 0.0))
            tail = (f"  shown={shown:.1f} labelled={labelled:.1f} used={used:.1f}"
                    if shown or labelled else "")
            print(describe(row) + tail)
        print()
        print(json.dumps(memory.stats(), indent=2, default=str))
    memory.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
