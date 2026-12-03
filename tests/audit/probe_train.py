"""Audit probes for aimemory.extractor.train. CPU only, scratch dirs only."""
import glob
import json
import os
import sys

import torch

SCR = os.environ["SCRATCH"]
FG = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--google--functiongemma-270m-it/snapshots/*/"))[0]


def unused_embedding_stats():
    from safetensors import safe_open
    from transformers import AutoTokenizer

    from aimemory.extractor.frame import LabelMap
    from aimemory.extractor.train.dataset import reserved_ids

    tok = AutoTokenizer.from_pretrained(FG)
    unused = reserved_ids(tok)
    lm = LabelMap.carve(unused, bos_id=tok.bos_token_id)
    with safe_open(os.path.join(FG, "model.safetensors"), "pt") as f:
        name = [k for k in f.keys() if "embed_tokens" in k][0]
        emb = f.get_tensor(name).float()
    ids = lm.output_ids + lm.slot_ids[:4] + [lm.answer_id]
    rows = emb[ids]
    normal = emb[tok.encode(" the cat sat on the mat", add_special_tokens=False)]
    cos = torch.nn.functional.cosine_similarity(rows[:5, None], rows[None, :5], dim=-1)
    print("== unused-token embeddings (functiongemma-270m, gemma3_text)")
    print("  label ids:", lm.output_ids, "slot0..3:", lm.slot_ids[:4], "answer:", lm.answer_id)
    print("  norms label/slot/answer rows:", [round(float(x), 3) for x in rows.norm(dim=-1)])
    print("  norms ordinary tokens:", [round(float(x), 3) for x in normal.norm(dim=-1)])
    print("  pairwise cosine among the 5 label rows:\n", cos.numpy().round(3))


def gemma4_config_roundtrip():
    import transformers
    from transformers import AutoConfig

    path = os.path.expanduser("~/.cache/huggingface/hub/gemma-4-26B-A4B-it-assistant/config.json")
    text = json.load(open(path))["text_config"]
    print("== Gemma 4 text config save_pretrained round trip, transformers", transformers.__version__)
    try:
        cfg = AutoConfig.for_model(**text)
    except Exception as error:
        print("  cannot build config:", type(error).__name__, error)
        return
    out = os.path.join(SCR, "g4cfg")
    cfg.save_pretrained(out)
    saved = json.load(open(os.path.join(out, "config.json")))
    for key in sorted(set(text) | set(saved)):
        if "head" in key or "layer_types" == key:
            a, b = text.get(key, "<absent>"), saved.get(key, "<absent>")
            if a != b:
                print(f"  CHANGED {key}: {str(a)[:80]} -> {str(b)[:80]}")
    print("  global_head_dim before/after:", text.get("global_head_dim"), saved.get("global_head_dim", "<absent>"))


def tiny_end_to_end():
    """dataset.build -> train (LoRA) -> merge -> evaluate, on a tiny random Gemma3 that
    shares functiongemma's tokenizer. Proves the plumbing runs, not that it learns."""
    from transformers import AutoTokenizer, Gemma3TextConfig, Gemma3ForCausalLM

    from aimemory.extractor import labelling
    from aimemory.extractor.train import dataset, finetune

    base = os.path.join(SCR, "tiny-base")
    tok = AutoTokenizer.from_pretrained(FG)
    cfg = Gemma3TextConfig(vocab_size=len(tok.get_vocab()) if False else 262144, hidden_size=32,
                           intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                           num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
                           sliding_window=64)
    torch.manual_seed(0)
    Gemma3ForCausalLM(cfg).save_pretrained(base)
    tok.save_pretrained(base)

    texts = ["I prefer tabs. The build is red today.", "We deploy on Fridays. Thanks!",
             "Hello there. I always use Helix as my editor.", "What time is it?"] * 6
    labels = os.path.join(SCR, "labels.jsonl")
    with open(labels, "w") as h:
        for i, t in enumerate(texts):
            w = labelling.slots(t)[0]
            lab = ["preference" if "prefer" in t[s:e] or "always" in t[s:e]
                   else "fact" if "deploy" in t[s:e] else "skip" for s, e in w]
            h.write(json.dumps({"text": t + " " * (i // 4), "spans": w, "labels": lab}) + "\n")
    data = os.path.join(SCR, "data")
    dataset.build(labels, base, data, log=lambda m: print("  dataset:", m[:160]))
    out = os.path.join(SCR, "tiny-model")
    report = finetune.train(data, base, out, epochs=2, batch_size=4, lora=True, lora_rank=4,
                            device="cpu", log=lambda m: print("  train:", m[:160]))
    print("  output files:", sorted(os.listdir(out)))

    # alignment: answer_logits vs. full logits computed by hand, left-padded batch
    from transformers import AutoModelForCausalLM
    from aimemory.extractor.frame import LabelMap
    model = AutoModelForCausalLM.from_pretrained(out).eval()
    lm = LabelMap.load(out)
    rows = finetune.load_split(os.path.join(data, "train.jsonl"))[:4]
    ids, mask, pos, lengths = finetune.collate(rows, 0, torch)
    oi = torch.tensor(lm.output_ids)
    with torch.no_grad():
        got = finetune.answer_logits(model, ids, mask, pos, lengths, oi, torch)
        bad = 0
        for i, row in enumerate(rows):
            seq = torch.tensor([row["input_ids"] + row["answer_ids"]])
            full = model(input_ids=seq).logits[0]
            n = len(row["answer_ids"])
            want = full[-n - 1:-1][:, oi]
            have = got[i, got.shape[1] - n:]
            bad += int(not torch.allclose(want, have, atol=1e-3))
    print("  answer_logits alignment mismatches (padded vs unpadded):", bad, "of", len(rows))
    # did the label/slot embedding rows change in the merged model? (LoRA all-linear does not train them)
    from safetensors import safe_open
    def row(path, i):
        with safe_open(glob.glob(os.path.join(path, "*.safetensors"))[0], "pt") as f:
            k = [k for k in f.keys() if "embed_tokens" in k][0]
            return f.get_slice(k)[i:i + 1]
    print("  label-0 embedding row unchanged by training:",
          torch.equal(row(base, lm.output_ids[0]), row(out, lm.output_ids[0])))


if __name__ == "__main__":
    which = sys.argv[1:] or ["emb", "cfg", "e2e"]
    if "emb" in which:
        unused_embedding_stats()
    if "cfg" in which:
        gemma4_config_roundtrip()
    if "e2e" in which:
        tiny_end_to_end()
