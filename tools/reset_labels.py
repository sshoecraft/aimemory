"""Drop a deployment's labels written before a cut-off, after copying them to
a backup table, and roll its reranker back to similarity order.

For a deployment whose stored labels are known to be wrong -- one whose
replies carry tool calls and that labelled them before 0.17.2, where the
strong tool-argument match marked every memory holding the ticker or order
text the agent repeated as used. Rolling back alone is not enough: the next
retrain reads the same labels from its window and learns the same thing.

The copy and the delete are one transaction, safe beside a running service
writing the same file. Rollback retires models; nothing is deleted from
`models`. Prints learning_stats() before and after.

    python3 tools/reset_labels.py DB IDENTITY --before EPOCH \\
        [--source used] [--backup labels_pre_0172] [--dry-run]
"""

import argparse
import json
import re
import sys

from aimemory import MemorySystem


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("database")
    parser.add_argument("identity")
    parser.add_argument("--before", type=float, required=True,
                        help="epoch seconds: labels written before this are dropped")
    parser.add_argument("--source", default="used",
                        help="label source to drop: used (read off replies) or feedback")
    parser.add_argument("--backup", default="labels_pre_0172", help="table the rows are copied to")
    parser.add_argument("--dry-run", action="store_true", help="count and report, change nothing")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", args.backup):
        parser.error("--backup must be a plain table name")

    memory = MemorySystem.open(args.database, identity=args.identity, with_embedder=False,
                               background=False)
    db = memory.store.db
    print("before:", json.dumps(memory.learning_stats(), default=str))
    where = "user_id = ? AND source = ? AND at < ?"
    params = (args.identity, args.source, args.before)
    count = db.execute(f"SELECT COUNT(*), SUM(value >= 0.5) FROM labels WHERE {where}",
                       params).fetchone()
    print(f"labels to drop: {count[0]} ({count[1] or 0} used), source {args.source!r}, "
          f"before {args.before}")
    if args.dry_run:
        return 0

    if db.in_transaction:
        db.commit()
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute(f"CREATE TABLE IF NOT EXISTS {args.backup} AS SELECT * FROM labels WHERE 0")
        copied = db.execute(f"INSERT INTO {args.backup} SELECT * FROM labels WHERE {where}",
                            params).rowcount
        dropped = db.execute(f"DELETE FROM labels WHERE {where}", params).rowcount
        if copied != dropped:
            raise RuntimeError(f"copied {copied} but would drop {dropped}")
        db.commit()
    except Exception:
        db.rollback()
        raise
    print(f"copied {copied} to {args.backup}, dropped {dropped}")

    for _ in range(50):
        if memory.learning_stats().get("stage") != "reranker":
            break
        print("rolled back to:", memory.rollback_model())
    print("after:", json.dumps(memory.learning_stats(), default=str))
    memory.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
