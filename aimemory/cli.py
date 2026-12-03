"""`aimemory`: maintenance commands for a memory database.

    aimemory reembed DATABASE [--identity ID] [--everything]
    aimemory prune DATABASE [--days N]
    aimemory erase DATABASE IDENTITY MEMORY_ID
    aimemory stats DATABASE [--identity ID]

`reembed` gives every live memory a vector from the configured embedding
model (AIMEM_EMBED_MODEL): after the model changes, older rows are left out of
vector search until it runs. `prune` deletes the request record older than
--days (default AIMEM_RETAIN_DAYS, 90), as the write queue does once a day.
`erase` deletes one memory for good, its words in the event log included.
"""

import argparse
import json
import sys

from . import embed
from .config import Config
from .store import Store


def open_store(database, with_embedder=False):
    config = Config()
    embedder = embed.build(config.embed_model, config.embed_backend) if with_embedder else None
    return Store(database, embedder=embedder), config


def cmd_reembed(args):
    store, _ = open_store(args.database, with_embedder=True)
    if not store.embedder.available:
        print("[aimemory] no embedding backend is available; nothing re-embedded",
              file=sys.stderr)
        return 1

    def progress(done, total):
        print(f"  {done}/{total}", flush=True)

    done = store.reembed(user_id=args.identity, everything=args.everything, progress=progress)
    print(f"[aimemory] re-embedded {done} memories with {store.embedder.name}")
    store.close()
    return 0


def cmd_prune(args):
    store, config = open_store(args.database)
    days = config.retain_days if args.days is None else args.days
    if days <= 0:
        print("[aimemory] retention is off (0 days); nothing pruned")
        return 0
    print(json.dumps(store.prune(days, keep_labelled=config.learn_window)))
    store.close()
    return 0


def cmd_erase(args):
    store, _ = open_store(args.database)
    erased = store.erase(args.identity, args.memory_id)
    store.close()
    print(f"[aimemory] {'erased' if erased else 'no such memory for that identity:'} "
          f"{args.memory_id}")
    return 0 if erased else 1


def cmd_stats(args):
    store, _ = open_store(args.database)
    where, params = ("WHERE user_id=?", (args.identity,)) if args.identity else ("", ())
    rows = store.db.execute(
        f"SELECT user_id, status, COUNT(*) AS n FROM memories {where} "
        f"GROUP BY user_id, status ORDER BY user_id, status", params).fetchall()
    models = store.db.execute(
        "SELECT v.model, v.dim, COUNT(*) AS n FROM vectors v JOIN memories m ON m.id=v.memory_id "
        f"{where.replace('user_id', 'm.user_id')} GROUP BY v.model, v.dim", params).fetchall()
    print(json.dumps({"memories": [dict(r) for r in rows],
                      "vectors": [dict(r) for r in models],
                      "pruned_at": store.pruned_at()}, indent=2))
    store.close()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aimemory", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("reembed", help="give live memories vectors from the configured model")
    p.add_argument("database")
    p.add_argument("--identity", default=None, help="one identity (default: every one)")
    p.add_argument("--everything", action="store_true",
                   help="every live memory, not only those the model cannot search")
    p.set_defaults(func=cmd_reembed)

    p = sub.add_parser("prune", help="delete the request record past retention")
    p.add_argument("database")
    p.add_argument("--days", type=float, default=None)
    p.set_defaults(func=cmd_prune)

    p = sub.add_parser("erase", help="delete one memory and its words in the event log")
    p.add_argument("database")
    p.add_argument("identity")
    p.add_argument("memory_id", type=int)
    p.set_defaults(func=cmd_erase)

    p = sub.add_parser("stats", help="memories by identity and status, vectors by model")
    p.add_argument("database")
    p.add_argument("--identity", default=None)
    p.set_defaults(func=cmd_stats)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
