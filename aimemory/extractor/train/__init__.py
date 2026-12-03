"""Training the extractor: teacher labels -> frames -> fine-tune -> GGUF/MLX.

    aimemory-extractor label    --db ~/.aimemory/*.db --base-url URL --model BIG -o labels.jsonl
    aimemory-extractor dataset  --labels labels.jsonl --base-model google/gemma-... -o data/
    aimemory-extractor train    --data data/ --base-model google/gemma-... -o model/
    aimemory-extractor evaluate --data data/ --model model/
    aimemory-extractor convert  --model model/ --llama-cpp ~/src/llama.cpp -o release/

`label` is the one step that calls a large model, and it is a deliberate,
offline run someone starts -- never something the library or the daemon does
on its own. Point it at a server other than one your apps are using if their
cache matters.

The training steps need torch, transformers and peft: pip install 'aimemory[train]'.
Lessons carried over from training earlier token-output models:

- score only the answer: the loss reads the label logits of the answer
  positions alone, never the whole sequence and never the full 262k-entry
  vocabulary (`logits_to_keep`);
- every row is built by the same frame builder the daemon uses;
- identical text with different labels is a contradiction in the data, and is
  dropped and reported rather than trained on;
- a falling loss proves nothing: held-out agreement per slot is the measure,
  and the best epoch is kept, not the last.
"""


def register(sub):
    from . import convert, dataset, finetune, teacher

    teacher.register(sub)
    dataset.register(sub)
    finetune.register(sub)
    convert.register(sub)
