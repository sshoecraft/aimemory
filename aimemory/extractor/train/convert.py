"""A trained extractor -> release files: GGUF (llama.cpp), MLX, and a manifest.

    aimemory-extractor convert --model model/ --llama-cpp ~/src/llama.cpp -o release/ [--mlx]

GGUF uses llama.cpp's own `convert_hf_to_gguf.py` (from a llama.cpp checkout),
which writes Q8_0 directly -- Q8_0 reproduced bf16 to four decimals on a
270M token-output model while halving the file. MLX uses `mlx_lm.convert` and only
runs on Apple Silicon. `aimemory_labels.json` goes beside each artifact, and
`manifest.json` lists every file with its sha256: exactly the [fetch] block a
user pastes into extractor.toml.

Conversion can cost agreement (0.9878 -> 0.9860 was measured on one
artifact), so measure each artifact: `aimemory-extractor evaluate` for the HF
checkpoint, and the daemon's `try` / the test suite for the GGUF.
"""

import json
import os
import shutil
import subprocess
import sys

from .. import frame as framing
from ..fetch import sha256_file


def find_converter(llama_cpp):
    candidates = [os.path.join(llama_cpp, "convert_hf_to_gguf.py"),
                  os.path.join(llama_cpp, "vendor", "llama.cpp", "convert_hf_to_gguf.py")]
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"convert_hf_to_gguf.py not found under {llama_cpp}")


def strip_unbacked_tokens(model_dir, log=print):
    """Remove every tokenizer entry the model has no embedding row for.

    Text-only Gemma checkpoints ship the multimodal tokenizer: tokenizer.json
    lists <image_soft_token>/<end_of_image> beyond vocab_size, and
    tokenizer_config.json re-declares them (image_token, eoi_token,
    model_specific_special_tokens) so the tokenizer re-registers them at load.
    llama.cpp asserts `max(tokenizer.vocab.values()) < vocab_size` and refuses.
    Keyed off which ids have weights, not off names. Idempotent.
    """
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as handle:
        config = json.load(handle)
    vocab_size = config.get("vocab_size") or (config.get("text_config") or {}).get("vocab_size")

    tj_path = os.path.join(model_dir, "tokenizer.json")
    with open(tj_path, encoding="utf-8") as handle:
        tj = json.load(handle)
    added = tj.get("added_tokens", [])
    dropped = [t for t in added if t["id"] >= vocab_size]
    if dropped:
        tj["added_tokens"] = [t for t in added if t["id"] < vocab_size]
        vocab = tj.get("model", {}).get("vocab")
        if isinstance(vocab, dict):
            tj["model"]["vocab"] = {k: v for k, v in vocab.items() if v < vocab_size}
        with open(tj_path, "w", encoding="utf-8") as handle:
            json.dump(tj, handle, ensure_ascii=False)
        for t in dropped:
            log(f"tokenizer.json: dropped id={t['id']} {t['content']!r} (no embedding row)")

    backed = set(tj.get("model", {}).get("vocab", {}))
    backed |= {t["content"] for t in tj.get("added_tokens", [])}

    tc_path = os.path.join(model_dir, "tokenizer_config.json")
    with open(tc_path, encoding="utf-8") as handle:
        tc = json.load(handle)
    changed = False
    for key, value in list(tc.items()):
        if isinstance(value, str) and value.startswith("<") and value.endswith(">") \
                and value not in backed:
            del tc[key]
            changed = True
            log(f"tokenizer_config.json: dropped {key} = {value!r}")
    specials = tc.get("model_specific_special_tokens")
    if isinstance(specials, dict):
        pruned = {k: v for k, v in specials.items() if v in backed}
        if len(pruned) != len(specials):
            tc["model_specific_special_tokens"] = pruned
            changed = True
    decoder = tc.get("added_tokens_decoder")
    if isinstance(decoder, dict):
        pruned = {k: v for k, v in decoder.items() if int(k) < vocab_size}
        if len(pruned) != len(decoder):
            tc["added_tokens_decoder"] = pruned
            changed = True
    if changed:
        with open(tc_path, "w", encoding="utf-8") as handle:
            json.dump(tc, handle, ensure_ascii=False, indent=2)


def sentencepiece_vocab(model_dir, base_model, log=print):
    """Put tokenizer.model beside the weights so llama.cpp takes the SPM path.

    The converter chooses its vocab route by file presence; save_pretrained()
    writes only tokenizer.json, so without this it falls into the BPE branch
    and dies on an unrecognised pre-tokenizer -- Gemma is expected to use SPM.
    """
    target = os.path.join(model_dir, "tokenizer.model")
    if os.path.isfile(target):
        return
    local = os.path.join(os.path.expanduser(base_model), "tokenizer.model")
    if os.path.isfile(local):
        shutil.copy(local, target)
        log(f"copied tokenizer.model from {base_model}")
        return
    try:
        from huggingface_hub import hf_hub_download
        shutil.copy(hf_hub_download(base_model, "tokenizer.model"), target)
        log(f"fetched tokenizer.model from {base_model}")
    except Exception as error:
        log(f"no tokenizer.model for {base_model} ({error}); the converter will try BPE")


def to_gguf(model_dir, llama_cpp, output, outtype="q8_0", log=print):
    converter = find_converter(os.path.expanduser(llama_cpp))
    base_model = framing.LabelMap.load(model_dir).base_model
    strip_unbacked_tokens(model_dir, log=log)
    if base_model:
        sentencepiece_vocab(model_dir, base_model, log=log)
    os.makedirs(output, exist_ok=True)
    target = os.path.join(output, f"extractor.{outtype.upper()}.gguf")
    command = [sys.executable, converter, model_dir, "--outfile", target, "--outtype", outtype]
    log("$ " + " ".join(command))
    subprocess.run(command, check=True)
    shutil.copy(os.path.join(model_dir, framing.LABELMAP_FILE),
                os.path.join(output, framing.LABELMAP_FILE))
    return target


def to_mlx(model_dir, output, quantize=True, log=print):
    target = os.path.join(output, "extractor-mlx")
    command = [sys.executable, "-m", "mlx_lm", "convert", "--hf-path", model_dir,
               "--mlx-path", target] + (["-q"] if quantize else [])
    log("$ " + " ".join(command))
    subprocess.run(command, check=True)
    shutil.copy(os.path.join(model_dir, framing.LABELMAP_FILE),
                os.path.join(target, framing.LABELMAP_FILE))
    return target


def manifest(output):
    files = {}
    for root, _, names in os.walk(output):
        for name in sorted(names):
            if name == "manifest.json":
                continue
            path = os.path.join(root, name)
            files[os.path.relpath(path, output)] = sha256_file(path)
    labels = json.load(open(os.path.join(output, framing.LABELMAP_FILE), encoding="utf-8")) \
        if os.path.isfile(os.path.join(output, framing.LABELMAP_FILE)) else {}
    data = {"labels_version": labels.get("labels_version"),
            "base_model": labels.get("base_model"), "files": files}
    with open(os.path.join(output, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    return data


def cmd(args):
    os.makedirs(args.output, exist_ok=True)
    if args.llama_cpp:
        path = to_gguf(args.model, args.llama_cpp, args.output, args.outtype)
        print(f"gguf: {path}")
    if args.mlx:
        path = to_mlx(args.model, args.output, quantize=not args.no_quantize)
        print(f"mlx: {path}")
    if not args.llama_cpp and not args.mlx:
        print("convert: give --llama-cpp and/or --mlx", file=sys.stderr)
        return 2
    data = manifest(args.output)
    print(json.dumps(data, indent=2))
    return 0


def register(sub):
    p = sub.add_parser("convert", help="GGUF/MLX release files and a sha256 manifest")
    p.add_argument("--model", required=True, help="a trained checkpoint directory")
    p.add_argument("--llama-cpp", default=os.environ.get("LLAMA_CPP_DIR", ""),
                   help="a llama.cpp checkout (for convert_hf_to_gguf.py)")
    p.add_argument("--outtype", default="q8_0")
    p.add_argument("--mlx", action="store_true", help="also write an MLX conversion")
    p.add_argument("--no-quantize", action="store_true")
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(func=cmd)
