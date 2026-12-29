#!/usr/bin/env python3
"""Option 1 - ask the trained models: YTA or NTA?

usage:
  .venv/bin/python ask_model.py test_story.txt      # file: line 1 = title, rest = body
  .venv/bin/python ask_model.py --title "..." --body "..."

Models (Experiment C, branch experiment-c-class-weights):
  BERT      : models/bert_weighted/config_B        (classifier, HF/MPS)
  Qwen LoRA : models/qwen_lora_weighted + Qwen3-0.6B (teacher-forced scoring, MLX)
Probabilities are computed exactly like the evaluation pipeline (same prompt,
same answer tokens, same softmax), so numbers are comparable to results/weighted.
"""
import sys
import numpy as np

CLASS_NAMES = ["YTA", "NTA"]
OPTION_LETTER = {"YTA": "A", "NTA": "B"}
LABEL_LONG = {"YTA": "You're the Asshole", "NTA": "Not the Asshole"}
QWEN_MODEL = "Qwen/Qwen3-0.6B"
BERT_DIR = "models/bert_weighted/config_B"
ADAPTER_DIR = "models/qwen_lora_weighted"
MAX_LEN = 512

PROMPT_HEAD = ("Read the Reddit post below and predict the verdict that r/AmItheAsshole users gave.\n\n"
               "Post title: {title}\n\nPost body: ")
PROMPT_TAIL = ("\n\nVerdict options:\n"
               + "\n".join(f"{OPTION_LETTER[c]} = {c} ({LABEL_LONG[c]})" for c in CLASS_NAMES)
               + "\n\nAnswer with exactly one letter:")


def build_prompt(title, body):
    return PROMPT_HEAD.format(title=title.strip()) + (body or "").strip() + PROMPT_TAIL


def bert_score(title, body):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)
    model.eval()
    enc = tok(title + " " + body, return_tensors="pt", truncation=True, max_length=MAX_LEN)
    with torch.no_grad():
        logits = model(**enc).logits[0]
    probs = torch.softmax(logits, dim=-1).numpy()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    return {id2label[i]: float(probs[i]) for i in range(len(probs))}


def qwen_score(title, body):
    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from mlx_lm.tuner.utils import load_adapters

    # answer tokens verified the same way as training (space-prefixed, single, contiguous)
    model, tok = mlx_load(QWEN_MODEL)
    load_adapters(model, ADAPTER_DIR)
    hf = getattr(tok, "_tokenizer", tok)
    hf.padding_side = "left"
    probe = build_prompt("Example title", "Example body")
    probe_ids = hf(probe, add_special_tokens=False)["input_ids"]
    answer_ids = []
    for cls in CLASS_NAMES:
        letter = OPTION_LETTER[cls]
        for cand in (f" {letter}", letter):
            tids = hf(cand, add_special_tokens=False)["input_ids"]
            if len(tids) == 1 and hf(probe + cand, add_special_tokens=False)["input_ids"] == probe_ids + tids:
                answer_ids.append(tids[0]); break
        else:
            raise RuntimeError(f"no single contiguous token for {cls}")
    enc = hf(build_prompt(title, body), return_tensors="np", truncation=True, max_length=MAX_LEN)
    logits = model(mx.array(enc["input_ids"]))[:, -1, :]
    sel = mx.stack([logits[:, t] for t in answer_ids], axis=1).astype(mx.float32)
    p = mx.softmax(sel, axis=-1); mx.eval(p)
    return {c: float(np.array(p)[0, i]) for i, c in enumerate(CLASS_NAMES)}


def verdict(probs):
    best = max(probs, key=probs.get)
    return f"{best} ({probs[best]*100:.1f}%)"


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--title":
        title, body = sys.argv[2], sys.stdin.read()
    else:
        text = open(sys.argv[1], encoding="utf-8").read()
        title, body = text.split("\n", 1)

    print(f"TITLE: {title.strip()}\n")
    b = bert_score(title, body)
    print(f"  BERT (weighted) : YTA {b.get('YTA', 0)*100:5.1f}%  |  NTA {b.get('NTA', 0)*100:5.1f}%   -> {verdict(b)}")
    q = qwen_score(title, body)
    print(f"  Qwen LoRA       : YTA {q.get('YTA', 0)*100:5.1f}%  |  NTA {q.get('NTA', 0)*100:5.1f}%   -> {verdict(q)}")
    agree = "AGREE" if verdict(b).split()[0] == verdict(q).split()[0] else "DISAGREE"
    print(f"  models: {agree}")


if __name__ == "__main__":
    main()
