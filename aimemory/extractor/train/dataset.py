"""Teacher labels -> token-id rows, with the daemon's own frame builder.

    {"input_ids": [...prompt...], "answer_ids": [one label id per slot]}

The reserved tokens are carved from the base tokenizer's `<unusedN>` entries
and written to `aimemory_labels.json` beside the rows; training copies it next
to the model, and the daemon reads it from there.

Before writing anything, rows are grouped by exact text: identical text with
different labels means the teacher contradicted itself, and those rows are
dropped and counted, never trained on. Identical rows are kept once.
"""

import json
import os
import random
import re
import sys

from .. import frame as framing


def reserved_ids(tokenizer):
    """Ids of `<unusedN>` tokens, in N order."""
    found = []
    vocab = tokenizer.get_vocab()
    for token, index in vocab.items():
        match = re.fullmatch(r"<unused(\d+)>", token)
        if match:
            found.append((int(match.group(1)), index))
    return [index for _, index in sorted(found)]


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def deduplicate(rows):
    """(kept rows, contradictions dropped, duplicates collapsed)."""
    groups = {}
    for row in rows:
        key = (" ".join(row["text"].split()), tuple(tuple(s) for s in row["spans"]))
        groups.setdefault(key, []).append(row)
    kept, contradictions, duplicates = [], 0, 0
    for group in groups.values():
        answers = {tuple(r["labels"]) for r in group}
        if len(answers) > 1:
            contradictions += len(group)
            continue
        duplicates += len(group) - 1
        kept.append(group[0])
    return kept, contradictions, duplicates


def build(labels_path, base_model, output, val_fraction=0.1, seed=0, log=print):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    unused = reserved_ids(tokenizer)
    labelmap = framing.LabelMap.carve(unused, bos_id=tokenizer.bos_token_id,
                                      base_model=base_model)

    rows, contradictions, duplicates = deduplicate(load_rows(labels_path))
    log(f"{len(rows)} windows ({contradictions} dropped as contradictory, "
        f"{duplicates} duplicates collapsed)")

    def tokenize(text):
        return tokenizer.encode(text, add_special_tokens=False)

    examples = []
    counts = {label: 0 for label in framing.OUTPUT_LABELS}
    for row in rows:
        window = [tuple(span) for span in row["spans"]]
        if not window or len(window) > framing.N_SLOT_MARKERS:
            continue
        labels = row["labels"]
        if len(labels) != len(window) or any(l not in framing.OUTPUT_LABELS for l in labels):
            continue
        for label in labels:
            counts[label] += 1
        examples.append({"input_ids": framing.build(row["text"], window, tokenize, labelmap),
                         "answer_ids": framing.answer_ids(labels, labelmap),
                         "text": row["text"]})

    rng = random.Random(seed)
    rng.shuffle(examples)
    n_val = max(1, int(len(examples) * val_fraction)) if len(examples) > 1 else 0
    splits = {"val": examples[:n_val], "train": examples[n_val:]}

    os.makedirs(output, exist_ok=True)
    for name, split in splits.items():
        with open(os.path.join(output, f"{name}.jsonl"), "w", encoding="utf-8") as handle:
            for example in split:
                handle.write(json.dumps(example) + "\n")
    labelmap.save(output)
    report = {"train": len(splits["train"]), "val": len(splits["val"]), "labels": counts,
              "contradictions": contradictions, "duplicates": duplicates,
              "base_model": base_model}
    with open(os.path.join(output, "dataset.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    log(json.dumps(report))
    # A decoded row, because structural checks cannot see a field that is
    # legally empty -- look at one.
    if examples:
        sample = examples[0]
        log("sample prompt: " + tokenizer.decode(sample["input_ids"])[:400].replace("\n", " "))
        log("sample answer: " + " ".join(labelmap.id_to_label[i] for i in sample["answer_ids"]))
    return report


def cmd(args):
    try:
        build(args.labels, args.base_model, args.output, args.val_fraction, args.seed)
    except ImportError:
        print("dataset needs transformers: pip install 'aimemory[train]'", file=sys.stderr)
        return 2
    return 0


def register(sub):
    p = sub.add_parser("dataset", help="build token-id training rows from teacher labels")
    p.add_argument("--labels", required=True)
    p.add_argument("--base-model", required=True, help="HF id or path of the base model")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(func=cmd)
