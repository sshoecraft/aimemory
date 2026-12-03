"""The fine-tuned extractor's input and output, as token ids.

The model never reads instructions and never writes text. Its input is the
message with a slot marker before each sentence; its output is exactly one
label token per slot, chosen by argmax over the label ids alone:

    [BOS] <S0> sentence 0 tokens <S1> sentence 1 tokens ... <ANSWER>
          -> L0 L1 ... L(n-1)      each one of <SKIP> <FACT> <PREFERENCE> ...

The marker and label tokens are carved out of the base tokenizer's reserved
`<unusedN>` tokens, so no embedding resize is needed and the GGUF conversion
path is the stock one. Which ids they are is decided once, at training time,
and shipped beside the model as `aimemory_labels.json`; the daemon reads it
from there and never assumes.

The same `build` produces training rows and live frames. A second frame builder
anywhere would train the model on a representation that does not exist at run
time.
"""

import json
import os

from .protocol import LABELS, LABELS_VERSION

LABELMAP_FILE = "aimemory_labels.json"
OUTPUT_LABELS = ("skip",) + LABELS
N_SLOT_MARKERS = 32


class LabelMap:
    def __init__(self, slot_ids, label_ids, answer_id, bos_id=None, base_model="",
                 labels_version=LABELS_VERSION):
        self.slot_ids = list(slot_ids)
        self.label_ids = dict(label_ids)          # label name -> token id
        self.answer_id = answer_id
        self.bos_id = bos_id
        self.base_model = base_model
        self.labels_version = labels_version
        self.id_to_label = {v: k for k, v in self.label_ids.items()}

    @property
    def output_ids(self):
        return [self.label_ids[name] for name in OUTPUT_LABELS]

    def to_json(self):
        return {"labels_version": self.labels_version, "slot_ids": self.slot_ids,
                "label_ids": self.label_ids, "answer_id": self.answer_id,
                "bos_id": self.bos_id, "base_model": self.base_model,
                "output_labels": list(OUTPUT_LABELS)}

    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, LABELMAP_FILE)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_json(), handle, indent=2)
        return path

    @classmethod
    def load(cls, path):
        if os.path.isdir(path):
            path = os.path.join(path, LABELMAP_FILE)
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("labels_version") != LABELS_VERSION:
            raise ValueError(
                f"{path}: model was trained for label set v{data.get('labels_version')}, "
                f"this aimemory uses v{LABELS_VERSION}")
        if tuple(data.get("output_labels", ())) != OUTPUT_LABELS:
            raise ValueError(f"{path}: output labels {data.get('output_labels')} differ "
                             f"from {OUTPUT_LABELS}")
        return cls(data["slot_ids"], data["label_ids"], data["answer_id"],
                   data.get("bos_id"), data.get("base_model", ""), data["labels_version"])

    @classmethod
    def carve(cls, unused_ids, bos_id=None, base_model=""):
        """Assign reserved ids: 32 slot markers, the output labels, ANSWER."""
        need = N_SLOT_MARKERS + len(OUTPUT_LABELS) + 1
        if len(unused_ids) < need:
            raise ValueError(f"need {need} reserved tokens, the tokenizer has {len(unused_ids)}")
        ids = list(unused_ids)[:need]
        slots = ids[:N_SLOT_MARKERS]
        labels = dict(zip(OUTPUT_LABELS, ids[N_SLOT_MARKERS:N_SLOT_MARKERS + len(OUTPUT_LABELS)]))
        return cls(slots, labels, ids[-1], bos_id, base_model)


def build(text, window, tokenize, labelmap):
    """Prompt token ids for one window of sentence spans (at most 32)."""
    if len(window) > len(labelmap.slot_ids):
        raise ValueError(f"{len(window)} slots, the label map has {len(labelmap.slot_ids)}")
    ids = [labelmap.bos_id] if labelmap.bos_id is not None else []
    for index, (start, end) in enumerate(window):
        ids.append(labelmap.slot_ids[index])
        ids.extend(tokenize(" " + " ".join(text[start:end].split())))
    ids.append(labelmap.answer_id)
    return ids


def answer_ids(labels, labelmap):
    """The target: one label token per slot ('skip' for slots not kept)."""
    return [labelmap.label_ids[label] for label in labels]
