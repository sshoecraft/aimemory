"""Does memory make a real model's answers better? And what do its replies
teach the learner?

    python3 tools/bench replies --endpoint URL --model NAME [--limit N]
                                [--api-key-env VAR] [--parallel 8] [--cross 50]

Every number elsewhere in the bench is a retrieval proxy (was the evidence
in the block?) or a label read off LoCoMo's gold answer, which no model
writes. Here a model answers. For every scorable question of the
conversations the detector was not tuned on, it is asked three ways, the
block attached to the user message exactly as the proxy attaches it
(`wire.attach_block`):

  none      no memory
  block     aimemory's block (similarity order, the shipped read path)
  gold      a block of exactly the memories that hold the question's
            evidence, rendered the same way: the ceiling

and each answer is scored against the gold answer by token F1 (LoCoMo's
metric: lowercased, punctuation and articles removed). Reported paired per
question, overall, per category, and on the questions whose block holds NO
evidence -- there the block can only distract, so block - none is what its
noise costs.

The ten off-topic probes are asked against each conversation's block and
without one: how often the detector says the reply used a memory (every
such label is false), and how far the answer moves (F1 between the two
replies).

The detector is then run on the `block` replies and scored against evidence
membership, beside its labels from the gold answer on the same requests
(precision, coverage, abstention); questions from OTHER conversations asked
against this one's block give its false-use rate on a real reply; and
non-evidence memories labelled used are tabled by length and digits, the
bias a reranker trained on these labels would learn.

Nothing here is sent anywhere unless this command is run with --endpoint.
Replies are cached under <bench dir>/replies/<model>.jsonl, keyed by the
request, so a rerun asks only for what is missing.
"""

import collections
import hashlib
import json
import os
import random
import re
import string
import threading
from concurrent.futures import ThreadPoolExecutor

from aimemory import terms, used
from aimemory.backends import HTTPBackend
from aimemory.inject import Injector
from aimemory.proxy import wire

from . import datasets, metrics

SYSTEM = ("You are a helpful assistant. Answer the user's question with a short phrase, "
          "not a sentence. If you do not know, say so.")

# -- scoring -------------------------------------------------------------------------

ARTICLES = re.compile(r"\b(a|an|the|and)\b")
PUNCT = str.maketrans("", "", string.punctuation)


def normalize(text):
    text = (text or "").lower().translate(PUNCT)
    return " ".join(ARTICLES.sub(" ", text).split())


def f1(prediction, truth):
    """Token F1 between two strings after `normalize` (LoCoMo's QA metric)."""
    p, t = normalize(prediction).split(), normalize(truth).split()
    if not p or not t:
        return float(p == t)
    common = sum((collections.Counter(p) & collections.Counter(t)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(t)
    return 2 * precision * recall / (precision + recall)


# -- requests ------------------------------------------------------------------------

class Request:
    def __init__(self, identity, memory, termstats, question, mode, messages, shown=(),
                 relevant=(), recall=None, text=None, answer=None):
        self.identity = identity
        self.memory = memory
        self.termstats = termstats
        self.question = question
        self.mode = mode
        self.messages = messages
        self.shown = list(shown)
        self.relevant = set(relevant)
        self.recall = recall
        self.text = text if text is not None else question.text
        self.answer = answer if answer is not None else (question.answer if question else None)
        digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()[:16]
        qid = question.id if question else self.text
        self.key = f"{identity.name}|{qid}|{mode}|{digest}"


def ask(text, block_text):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    if block_text:
        messages, _ = wire.attach_block(messages, block_text)
    return messages


def gold_block(bench, memory, identity, question):
    """The memories holding the question's evidence, rendered as the block
    renders (oldest first, dated), with no budget: the ceiling."""
    built = bench.built[identity.name]
    ids = [mid for mid, turns in built.memory_turns.items() if turns & question.evidence]
    memories = memory.store.by_ids(ids, user_id=identity.name)
    if not memories:
        return None
    return Injector(memory.store, token_budget=10 ** 6, per_read_max=len(memories)).build(memories)


def build_requests(bench, cfg, static_block, held, cross, limit, probes, rng):
    out = []
    for identity in held:
        memory = bench.memory(identity, cfg)
        termstats = terms.stats_for(memory.store, identity.name)
        own = [q for q in identity.questions if q.evidence and q.answer]
        if limit:
            own = rng.sample(own, min(limit, len(own)))
        for question in own:
            _, choice = static_block(memory, question.text)
            block = choice.block
            shown = block.memories if block else []
            relevant = {m.id for m in shown if bench.turns(identity, [m]) & question.evidence}
            recall = metrics.fraction(question.evidence, bench.turns(identity, shown))
            common = dict(shown=shown, relevant=relevant, recall=recall)
            out.append(Request(identity, memory, termstats, question, "none",
                               ask(question.text, None), **common))
            out.append(Request(identity, memory, termstats, question, "block",
                               ask(question.text, block.text if block else None), **common))
            gold = gold_block(bench, memory, identity, question)
            if gold is not None:
                out.append(Request(identity, memory, termstats, question, "gold",
                                   ask(question.text, gold.text), **common))
        others = [q for i in bench.identities if i.name != identity.name
                  for q in i.questions if q.answer]
        for question in rng.sample(others, min(cross, len(others))):
            _, choice = static_block(memory, question.text)
            if choice.block:
                out.append(Request(identity, memory, termstats, question, "cross",
                                   ask(question.text, choice.block.text),
                                   shown=choice.block.memories))
        for probe in probes:
            _, choice = static_block(memory, probe)
            if not choice.block:
                continue
            out.append(Request(identity, memory, termstats, None, "probe",
                               ask(probe, choice.block.text), shown=choice.block.memories,
                               text=probe, answer=""))
            out.append(Request(identity, memory, termstats, None, "probe-none",
                               ask(probe, None), text=probe, answer=""))
    return out


# -- the endpoint --------------------------------------------------------------------

def cache_path(model, suffix=".jsonl"):
    directory = os.path.join(datasets.bench_dir(), "replies")
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, re.sub(r"[^A-Za-z0-9._-]+", "-", model) + suffix)


class Cache:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.rows = {}
        if os.path.exists(path):
            with open(path) as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        self.rows[row["key"]] = row

    def get(self, key):
        return self.rows.get(key)

    def put(self, row):
        with self.lock:
            self.rows[row["key"]] = row
            with open(self.path, "a") as handle:
                handle.write(json.dumps(row) + "\n")


def cached_only(cache, requests, max_tokens):
    """(requests, replies) for what the cache already answers in full: a
    report on a run still in progress, asking the endpoint nothing."""
    pairs = []
    for request in requests:
        row = cache.get(request.key)
        if row is None or (row.get("finish_reason") == "length"
                           and (row.get("max_tokens") or 0) < max_tokens):
            continue
        pairs.append((request, row))
    return [p[0] for p in pairs], [p[1] for p in pairs]


def ask_all(backend, cache, requests, parallel, max_tokens):
    """The reply for every request, from the cache or the endpoint. The raw
    response is read, not HTTPBackend.generate's message: the detector needs
    finish_reason, which lives on the choice."""
    done = [0]
    lock = threading.Lock()

    def one(request):
        row = cache.get(request.key)
        if row is not None and row.get("finish_reason") == "length" and \
                (row.get("max_tokens") or 0) < max_tokens:
            row = None          # cut off under a smaller cap: ask again
        if row is None:
            body = {"model": backend.model, "messages": request.messages, "temperature": 0.0,
                    "max_tokens": max_tokens}
            response = backend.client.post(f"{backend.endpoint}/chat/completions", json=body)
            if response.status_code >= 400:
                raise RuntimeError(f"{response.status_code}: {response.text[:300]}")
            data = response.json()
            choice = (data.get("choices") or [{}])[0]
            row = {"key": request.key,
                   "content": (choice.get("message") or {}).get("content") or "",
                   "finish_reason": choice.get("finish_reason"),
                   "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
                   "max_tokens": max_tokens}
            cache.put(row)
            with lock:
                done[0] += 1
                if done[0] % 200 == 0:
                    print(f"    {done[0]} asked", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        return list(pool.map(one, requests))


# -- reports -------------------------------------------------------------------------

def paired(label, deltas):
    mean, lo, hi = metrics.bootstrap_fast(deltas, seed=1)
    wins, losses = metrics.sign_counts(deltas)
    n = len([d for d in deltas if d is not None])
    return (f"  {label:<34} {mean * 100:+6.2f} [{lo * 100:+6.2f}, {hi * 100:+6.2f}]  "
            f"better {wins} / worse {losses}  (n={n})")


def answer_report(requests, replies):
    scores = collections.defaultdict(dict)       # question id -> mode -> F1
    meta = {}
    for request, reply in zip(requests, replies):
        if request.mode in ("none", "block", "gold"):
            scores[request.question.id][request.mode] = f1(reply["content"], request.answer)
            meta[request.question.id] = request
    keys = [k for k, s in scores.items() if {"none", "block", "gold"} <= set(s)]
    print(f"\n  ANSWER QUALITY: token F1 against the gold answer, {len(keys)} questions "
          f"asked three ways")
    print(f"  {'':<12} {'n':>5} {'none':>7} {'block':>7} {'gold':>7}")
    groups = [("all", keys)] + [
        (f"cat {c}", [k for k in keys if meta[k].question.category == c]) for c in (1, 2, 3, 4)] + [
        ("no evidence", [k for k in keys if not meta[k].recall]),
        ("some", [k for k in keys if meta[k].recall and meta[k].recall < 1]),
        ("all evidence", [k for k in keys if meta[k].recall == 1])]
    for name, sel in groups:
        if not sel:
            continue
        print(f"  {name:<12} {len(sel):>5} " + " ".join(
            f"{metrics.mean(scores[k][m] for k in sel) * 100:>7.1f}" for m in ("none", "block", "gold")))
    print()
    print(paired("block - none", [scores[k]["block"] - scores[k]["none"] for k in keys]))
    print(paired("gold - none (the ceiling)", [scores[k]["gold"] - scores[k]["none"] for k in keys]))
    print(paired("gold - block (left on the table)",
                 [scores[k]["gold"] - scores[k]["block"] for k in keys]))
    noise = [k for k in keys if not meta[k].recall]
    print(paired("block - none, block holds no evidence",
                 [scores[k]["block"] - scores[k]["none"] for k in noise]))
    return {k: dict(scores[k], recall=meta[k].recall, category=meta[k].question.category,
                    identity=meta[k].identity.name) for k in keys}


def probe_report(requests, replies):
    pairs = {}
    for request, reply in zip(requests, replies):
        if request.mode in ("probe", "probe-none"):
            pairs.setdefault((request.identity.name, request.text), {})[request.mode] = \
                (request, reply)
    done = [p for p in pairs.values() if "probe" in p and "probe-none" in p]
    if not done:
        return
    contaminated, moved = 0, []
    for p in done:
        request, reply = p["probe"]
        labels = used.detect(request.shown, reply["content"], SYSTEM + "\n" + request.text,
                             request.termstats, finish_reason=reply.get("finish_reason"))
        contaminated += any(l.value == 1 for l in labels)
        moved.append(f1(reply["content"], p["probe-none"][1]["content"]))
    print(f"\n  OFF-TOPIC PROBES with a block: {len(done)} probe-conversation pairs")
    print(f"    replies the detector says used a memory (all false): {contaminated} "
          f"({contaminated / len(done):.0%})")
    print(f"    F1 between the answer with and without the block: mean "
          f"{metrics.mean(moved):.2f}; identical {sum(1 for m in moved if m == 1.0)}, "
          f"under 0.5 {sum(1 for m in moved if m < 0.5)}")


def label_row(labels, shown, relevant):
    by_id = {m.id: m for m in shown}
    return {"tp": sum(1 for l in labels if l.value == 1 and l.memory_id in relevant),
            "fp": sum(1 for l in labels if l.value == 1 and l.memory_id not in relevant),
            "abstain": sum(1 for l in labels if l.value is None),
            "shown": len(shown), "relevant": len(relevant),
            "negatives": [(len(by_id[l.memory_id].text or ""),
                           bool(re.search(r"\d", by_id[l.memory_id].text or "")), l.value)
                          for l in labels
                          if l.value is not None and l.memory_id not in relevant]}


def tally(rows, edges):
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    with_ev = [r for r in rows if r["relevant"]]
    shown = sum(r["shown"] for r in rows)
    echo = {}
    for r in rows:
        for length, digit, value in r["negatives"]:
            bucket = (sum(1 for e in edges if length > e), digit)
            hits, total = echo.get(bucket, (0, 0))
            echo[bucket] = (hits + value, total + 1)
    return {"precision": tp / (tp + fp) if tp + fp else float("nan"),
            "coverage": (sum(1 for r in with_ev if r["tp"]) / len(with_ev)
                         if with_ev else float("nan")),
            "abstain": sum(r["abstain"] for r in rows) / shown if shown else float("nan"),
            "used_per_request": (tp + fp) / len(rows) if rows else float("nan"),
            "echo": echo, "requests": len(rows)}


def detector_report(requests, replies):
    rows = {"reply": [], "gold": [], "cross": []}
    lengths = []
    for request, reply in zip(requests, replies):
        if request.mode not in ("block", "cross") or not request.shown:
            continue
        present = SYSTEM + "\n" + request.text
        labels = used.detect(request.shown, reply["content"], present, request.termstats,
                             finish_reason=reply.get("finish_reason"))
        lengths.extend(len(m.text or "") for m in request.shown)
        category = request.question.category
        if request.mode == "cross":
            rows["cross"].append(dict(label_row(labels, request.shown, set()), category=category))
            continue
        rows["reply"].append(dict(label_row(labels, request.shown, request.relevant),
                                  category=category))
        gold = used.detect(request.shown, request.answer, request.text, request.termstats)
        rows["gold"].append(dict(label_row(gold, request.shown, request.relevant),
                                 category=category))
    lengths.sort()
    edges = [lengths[len(lengths) // 3], lengths[2 * len(lengths) // 3]] if lengths else [0, 0]
    print(f"\n  DETECTOR on the block replies (labels read off the gold answer for the same "
          f"requests beside them); memory length terciles at {edges[0]} / {edges[1]} chars")
    print(f"  {'source':<8} {'cats':<6} {'requests':>8} {'precision':>9} {'coverage':>8} "
          f"{'abstain':>7} {'used/req':>8}")
    for source in ("gold", "reply"):
        for name, cats in (("1/3/4", (1, 3, 4)), ("all", (1, 2, 3, 4, 5))):
            t = tally([r for r in rows[source] if r["category"] in cats], edges)
            print(f"  {source:<8} {name:<6} {t['requests']:>8} {t['precision']:>9.3f} "
                  f"{t['coverage']:>8.3f} {t['abstain']:>7.3f} {t['used_per_request']:>8.2f}")
    shown_cross = sum(r["shown"] for r in rows["cross"])
    false_cross = sum(r["fp"] for r in rows["cross"])
    print(f"\n  cross-conversation: {len(rows['cross'])} requests, {false_cross} of "
          f"{shown_cross} shown memories labelled used ({false_cross / max(1, shown_cross):.1%}; "
          f"every one false)")
    print("  non-evidence memories labelled used, by length tercile and digits:")
    for source in ("gold", "reply"):
        echo = tally(rows[source], edges)["echo"]
        cells = []
        for tercile in (0, 1, 2):
            for digit in (False, True):
                hits, total = echo.get((tercile, digit), (0, 0))
                cells.append(f"t{tercile}{'d' if digit else '-'} "
                             f"{hits / total if total else float('nan'):.3f} (n={total})")
        print(f"    {source:<6} " + "  ".join(cells))
    return rows


def main(bench, cfg, args, static_block, tune, probes):
    key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    backend = HTTPBackend(args.endpoint, args.model, api_key=key, timeout=900.0)
    cache = Cache(cache_path(args.model))
    held = [i for i in bench.identities if i.name not in tune]
    requests = build_requests(bench, cfg, static_block, held, args.cross, args.limit, probes,
                              random.Random(args.seed))
    counts = collections.Counter(r.mode for r in requests)
    cached = sum(1 for r in requests if cache.get(r.key))
    print(f"  {len(requests)} requests {dict(counts)}; {cached} cached; asking {args.model} "
          f"at {args.endpoint}", flush=True)
    if args.cached_only:
        requests, replies = cached_only(cache, requests, args.max_tokens)
        print(f"  cached only: reporting on {len(requests)} answered requests", flush=True)
    else:
        replies = ask_all(backend, cache, requests, args.parallel, args.max_tokens)
    backend.close()
    truncated = sum(1 for r in replies if r.get("finish_reason") == "length")
    print(f"  {truncated} replies truncated at max_tokens={args.max_tokens}")

    answers = answer_report(requests, replies)
    probe_report(requests, replies)
    labels = detector_report(requests, replies)
    for memory in {id(r.memory): r.memory for r in requests}.values():
        memory.close()
    out = cache_path(args.model, "-report.json")
    with open(out, "w") as handle:
        json.dump({"model": args.model, "answers": answers, "labels": labels}, handle,
                  default=str)
    print(f"\n  wrote {out}")


__all__ = ["main", "f1", "normalize"]
