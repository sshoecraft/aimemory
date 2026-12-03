"""Fine-tune a base model to answer the extractor's question with label tokens.

Rows are left-padded so every answer ends at the end of the sequence. The model
is asked for only the last `max_answer + 1` positions' logits
(`logits_to_keep`), and the loss is cross-entropy over the five label ids alone
at the answer positions -- the same restricted argmax the daemon decodes with.
With a 262,144-entry vocabulary, asking for every position's full logits is
gigabytes per batch; this asks for a few hundred numbers.

Held-out agreement (per slot, and keep-vs-skip) is measured every epoch, and
the best epoch's weights are the ones saved.
"""

import json
import math
import os
import shutil
import sys
import time

from .. import frame as framing


def load_split(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def training_stack():
    """(torch, transformers) or a SystemExit that says what to install.

    transformers checks its huggingface-hub pin at import and raises an
    ImportError whose advice ("pip install transformers -U") does not help
    when another package in the environment holds the hub back -- fastembed
    0.9 caps it below 1.x's successor. Training belongs in its own
    environment, and the message says so."""
    try:
        import torch
        import transformers
    except ImportError as error:
        text = str(error)
        if "huggingface-hub" in text or "huggingface_hub" in text:
            raise SystemExit(
                f"aimemory-extractor train: {text.splitlines()[0]}\n"
                "Another package here (fastembed, for aimemory's embedder) holds "
                "huggingface-hub at a version transformers refuses. Train in a separate "
                "environment: python3 -m venv ~/.venvs/aimemory-train && "
                "~/.venvs/aimemory-train/bin/pip install 'aimemory[train]'") from error
        raise SystemExit(f"aimemory-extractor train needs the training extra "
                         f"(pip install 'aimemory[train]'): {text}") from error
    return torch, transformers


def label_token_ids(labelmap):
    """The token rows the extractor's answers are made of: label outputs,
    slot markers and the answer marker. They are reserved (unused) tokens in
    the base model, so their embedding rows are untrained; LoRA on the linear
    layers never touches an embedding, and the model can only learn to point
    at rows that stay random. These rows are trained directly."""
    ids = list(labelmap.output_ids) + list(labelmap.slot_ids) + [labelmap.answer_id]
    return sorted({int(i) for i in ids if i is not None})


def restore_base_config(base_model, output, log=print):
    """Put the base model's config.json back over the one save_pretrained
    wrote. Weights and vocabulary are unchanged by training, but a newer
    transformers rewrites some configs on save -- Gemma 4's
    `global_head_dim` became a per-layer entry -- and llama.cpp's converter
    then fails on the saved model (KeyError: 'global_head_dim')."""
    if os.path.isdir(base_model):
        source = os.path.join(base_model, "config.json")
    else:
        from transformers.utils import cached_file
        source = cached_file(base_model, "config.json")
    if source and os.path.isfile(source):
        shutil.copyfile(source, os.path.join(output, "config.json"))
        log(f"config.json restored from {source}")


def collate(batch, pad_id, torch):
    """Left-pad prompt+answer; return tensors and the per-row answer lengths."""
    sequences = [row["input_ids"] + row["answer_ids"] for row in batch]
    width = max(len(s) for s in sequences)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, sequence in enumerate(sequences):
        ids[i, width - len(sequence):] = torch.tensor(sequence, dtype=torch.long)
        mask[i, width - len(sequence):] = 1
    positions = (mask.cumsum(dim=1) - 1).clamp(min=0)
    lengths = [len(row["answer_ids"]) for row in batch]
    return ids, mask, positions, lengths


def answer_logits(model, ids, mask, positions, lengths, output_ids, torch):
    """(B, max_n, n_labels) label logits at each answer position.

    The logit at sequence position t predicts token t+1. The answer's j-th
    token sits at width - n + j, so it is predicted at width - n + j - 1.
    """
    keep = max(lengths) + 1
    out = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                logits_to_keep=keep)
    logits = out.logits[:, :-1, :]                     # (B, keep-1, V): predicts last keep-1
    picked = logits[..., output_ids]                    # (B, max_n, n_labels)
    return picked


def targets(batch, lengths, labelmap, torch):
    """(B, max_n) class indices into output_ids, -100 where a row is shorter."""
    order = {token: i for i, token in enumerate(labelmap.output_ids)}
    width = max(lengths)
    out = torch.full((len(batch), width), -100, dtype=torch.long)
    for i, row in enumerate(batch):
        n = len(row["answer_ids"])
        out[i, width - n:] = torch.tensor([order[t] for t in row["answer_ids"]])
    return out


def evaluate(model, rows, labelmap, pad_id, batch_size, torch, device):
    """Per-slot agreement, keep-vs-skip agreement, and a confusion count."""
    model.eval()
    output_ids = torch.tensor(labelmap.output_ids, device=device)
    right = total = keep_right = 0
    confusion = {}
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            ids, mask, positions, lengths = collate(batch, pad_id, torch)
            ids, mask, positions = ids.to(device), mask.to(device), positions.to(device)
            logits = answer_logits(model, ids, mask, positions, lengths, output_ids, torch)
            want = targets(batch, lengths, labelmap, torch).to(device)
            pred = logits.argmax(dim=-1)
            valid = want != -100
            right += int(((pred == want) & valid).sum())
            total += int(valid.sum())
            keep_right += int((((pred == 0) == (want == 0)) & valid).sum())
            for p, w in zip(pred[valid].tolist(), want[valid].tolist()):
                key = f"{framing.OUTPUT_LABELS[w]}->{framing.OUTPUT_LABELS[p]}"
                confusion[key] = confusion.get(key, 0) + 1
    model.train()
    if total == 0:
        return {"agreement": 0.0, "keep_agreement": 0.0, "slots": 0, "confusion": {}}
    return {"agreement": round(right / total, 4), "keep_agreement": round(keep_right / total, 4),
            "slots": total, "confusion": confusion}


def train(data, base_model, output, epochs=3, lr=2e-4, batch_size=8, lora=True,
          lora_rank=16, patience=2, max_steps=0, device=None, log=print):
    torch, _ = training_stack()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    labelmap = framing.LabelMap.load(data)
    train_rows = load_split(os.path.join(data, "train.jsonl"))
    val_rows = load_split(os.path.join(data, "val.jsonl"))
    if not train_rows:
        raise ValueError(f"{data}/train.jsonl is empty")

    device = device or ("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    if lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank,
                                                 lora_dropout=0.05,
                                                 target_modules="all-linear",
                                                 trainable_token_indices=label_token_ids(
                                                     labelmap),
                                                 task_type="CAUSAL_LM"))
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    output_ids = torch.tensor(labelmap.output_ids, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)

    best, best_epoch, stale, step = -1.0, -1, 0, 0
    best_score = (-1.0, -1.0)
    history = []
    staging = output + ".best"
    started = time.time()
    for epoch in range(epochs):
        order = torch.randperm(len(train_rows)).tolist()
        running = 0.0
        batches = 0
        for start in range(0, len(order), batch_size):
            batch = [train_rows[i] for i in order[start:start + batch_size]]
            ids, mask, positions, lengths = collate(batch, pad_id, torch)
            ids, mask, positions = ids.to(device), mask.to(device), positions.to(device)
            logits = answer_logits(model, ids, mask, positions, lengths, output_ids, torch)
            want = targets(batch, lengths, labelmap, torch).to(device)
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]).float(), want.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss)
            batches += 1
            step += 1
            if max_steps and step >= max_steps:
                break
        result = evaluate(model, val_rows, labelmap, pad_id, batch_size, torch, device)
        result.update({"epoch": epoch, "train_loss": round(running / max(1, batches), 4),
                       "seconds": round(time.time() - started, 1)})
        history.append(result)
        log(json.dumps({k: v for k, v in result.items() if k != "confusion"}))
        # Best by agreement, then keep-vs-skip agreement: a tie on the first is
        # broken by the decision that matters most -- whether to keep at all.
        score = (result["agreement"], result["keep_agreement"])
        if best_epoch < 0 or score > best_score:
            best, best_score, best_epoch, stale = result["agreement"], score, epoch, 0
            # The adapter alone while training (merging would end training);
            # the full model for a full fine-tune.
            if os.path.isdir(staging):
                shutil.rmtree(staging)
            model.save_pretrained(staging, safe_serialization=True)
        else:
            stale += 1
            if stale >= patience:
                log(f"stopping: no improvement for {patience} epochs")
                break
        if max_steps and step >= max_steps:
            break

    if os.path.isdir(output):
        shutil.rmtree(output)
    if lora:
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype)
        merged = PeftModel.from_pretrained(base, staging).merge_and_unload()
        merged.save_pretrained(output, safe_serialization=True)
        shutil.rmtree(staging)
    else:
        os.replace(staging, output)
    restore_base_config(base_model, output, log=log)
    tokenizer.save_pretrained(output)
    labelmap.save(output)
    report = {"best_epoch": best_epoch, "best_agreement": best, "history": history,
              "base_model": base_model, "lora": lora, "train_rows": len(train_rows),
              "val_rows": len(val_rows)}
    with open(os.path.join(output, "training.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    log(f"saved epoch {best_epoch} (agreement {best}) to {output}")
    return report


def cmd_train(args):
    try:
        train(args.data, args.base_model, args.output, epochs=args.epochs, lr=args.lr,
              batch_size=args.batch_size, lora=not args.full, lora_rank=args.lora_rank,
              patience=args.patience, max_steps=args.max_steps, device=args.device)
    except ImportError as error:
        print(f"train needs torch, transformers and peft: pip install 'aimemory[train]' "
              f"({error})", file=sys.stderr)
        return 2
    return 0


def cmd_evaluate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    labelmap = framing.LabelMap.load(args.model)
    rows = load_split(os.path.join(args.data, args.split + ".jsonl"))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    print(json.dumps(evaluate(model, rows, labelmap, pad_id, args.batch_size, torch, device),
                     indent=2))
    return 0


def register(sub):
    p = sub.add_parser("train", help="fine-tune the extractor on built rows")
    p.add_argument("--data", required=True)
    p.add_argument("--base-model", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--full", action="store_true", help="full fine-tune instead of LoRA")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="held-out agreement of a trained extractor")
    e.add_argument("--data", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--split", default="val")
    e.add_argument("--batch-size", type=int, default=8)
    e.add_argument("--device", default=None)
    e.set_defaults(func=cmd_evaluate)
