"""Teacher labels: a large model labels sentence slots, offline.

Reads user messages from aimemory databases (their `user_turn` events -- the
verbatim log) and/or JSONL files of {"text": ...}, splits each with the
library's splitter, asks the teacher the extractor's own question, and writes
one row per window:

    {"text": "...", "spans": [[s, e], ...], "labels": ["skip", "fact", ...],
     "teacher": "model-name"}

Rows are appended and the output is resumable: texts already labelled are
skipped on a re-run.
"""

import glob
import hashlib
import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor

from .. import labelling
from ..backends import OpenAIBackend
from ..frame import OUTPUT_LABELS


def messages_from_db(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = db.execute("SELECT data FROM events WHERE kind='user_turn' ORDER BY id").fetchall()
    except sqlite3.OperationalError:
        rows = []
    finally:
        db.close()
    for (data,) in rows:
        try:
            text = json.loads(data or "{}").get("text", "")
        except ValueError:
            continue
        if text.strip():
            yield text


def messages_from_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                text = json.loads(line).get("text", "")
            except ValueError:
                continue
            if isinstance(text, str) and text.strip():
                yield text


def text_key(text):
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def already_done(path):
    done = set()
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    done.add(text_key(json.loads(line)["text"]))
                except (ValueError, KeyError):
                    continue
    return done


def label_message(backend, text):
    rows = []
    for window in labelling.slots(text):
        if not window:
            continue
        kept = backend.label(text, window)
        labels = [kept.get(i, "skip") for i in range(len(window))]
        rows.append({"text": text, "spans": [list(span) for span in window],
                     "labels": labels, "teacher": backend.model})
    return rows


def run(sources_db, sources_jsonl, output, section, key="", workers=4, limit=0, log=print):
    backend = OpenAIBackend(section, key)
    texts = []
    seen = already_done(output)
    for pattern in sources_db:
        for path in sorted(glob.glob(os.path.expanduser(pattern))):
            texts.extend(messages_from_db(path))
    for path in sources_jsonl:
        texts.extend(messages_from_jsonl(path))
    todo = []
    for text in texts:
        key_ = text_key(text)
        if key_ in seen:
            continue
        seen.add(key_)
        todo.append(text)
    if limit:
        todo = todo[:limit]
    log(f"{len(todo)} messages to label with {backend.model} at {backend.endpoint}")

    counts = {label: 0 for label in OUTPUT_LABELS}
    failed = 0
    with open(output, "a", encoding="utf-8") as out, ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(label_message, backend, text) for text in todo]
        for done, future in enumerate(futures, 1):
            try:
                rows = future.result()
            except Exception as error:
                failed += 1
                log(f"  teacher failed: {type(error).__name__}: {error}")
                continue
            for row in rows:
                for label in row["labels"]:
                    counts[label] += 1
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if done % 50 == 0:
                out.flush()
                log(f"  {done}/{len(todo)}")
    backend.close()
    log(f"done: {sum(counts.values())} slots labelled {counts}, {failed} messages failed")
    return counts, failed


def cmd(args):
    section = {"base_url": args.base_url, "model": args.model, "timeout": args.timeout,
               "extra": json.loads(args.extra) if args.extra else {},
               "structured": not args.no_structured}
    key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if not args.db and not args.jsonl:
        print("label: give --db and/or --jsonl sources", file=sys.stderr)
        return 2
    run(args.db or [], args.jsonl or [], args.output, section, key=key,
        workers=args.workers, limit=args.limit)
    return 0


def register(sub):
    p = sub.add_parser("label", help="teacher-label user messages with a large model")
    p.add_argument("--db", action="append", help="aimemory database(s); globs allowed")
    p.add_argument("--jsonl", action="append", help="JSONL file(s) of {\"text\": ...}")
    p.add_argument("--base-url", required=True, help="OpenAI-compatible teacher endpoint")
    p.add_argument("--model", required=True, help="the teacher model (a large one)")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--extra", default="", help="JSON merged into every request body, e.g. "
                   "'{\"chat_template_kwargs\": {\"enable_thinking\": false}}'")
    p.add_argument("--no-structured", action="store_true",
                   help="the server does not support response_format json_schema")
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(func=cmd)
