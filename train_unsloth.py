"""One-shot Unsloth training script for Scruples (CUDA only — Unsloth does not run on Mac/MPS).

    python train_unsloth.py --model unsloth/Qwen3-0.6B-Base --max-steps 400
    python train_unsloth.py --model unsloth/Qwen3-4B-Instruct-2507 --max-steps 300 --load-in-4bit
"""

from __future__ import annotations

import argparse
import json
from datasets import Dataset

from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTConfig, SFTTrainer

MODEL_DEFAULT = "unsloth/Qwen3-0.6B-Base"
MAX_SEQ_LEN = 2048
SEED = 3407


def load_jsonl(path: str) -> Dataset:
    rows = [json.loads(l) for l in open(path)]
    return Dataset.from_list([{"messages": r["messages"]} for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--out", default="scruples_lora")
    args = ap.parse_args()

    train_ds = load_jsonl("data/anecdotes_train.jsonl")
    val_ds = load_jsonl("data/anecdotes_val.jsonl")
    print(f"train={len(train_ds)} val={len(val_ds)}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,
        load_in_4bit=args.load_in_4bit,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=args.lora_r * 2,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )

    def format(example):
        # enable_thinking=False keeps answers short (no <think> blocks)
        return {
            "text": tokenizer.apply_chat_template(
                example["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
        }

    train_fmt = train_ds.map(format)
    val_fmt = val_ds.map(format)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_fmt,
        eval_dataset=val_fmt,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=MAX_SEQ_LEN,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=1,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            warmup_ratio=0.03,
            lr_scheduler_type="linear",
            logging_steps=25,
            optim="adamw_8bit",
            weight_decay=0.0,
            seed=SEED,
            output_dir="checkpoints",
            report_to="none",
        ),
    )
    # only compute loss on the assistant's answer, not the story prompt
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    trainer.train()

    model.save_pretrained(args.out)          # LoRA adapter only
    tokenizer.save_pretrained(args.out)
    print(f"saved LoRA adapter to ./{args.out}")

    # quick sanity generation
    FastLanguageModel.for_inference(model)
    msgs = [
        {"role": "system", "content": "You are an expert in everyday ethics. Answer with exactly one word."},
        {"role": "user", "content": "Story: I ate my roommate's leftovers without asking. Action being judged: eating my roommate's leftovers.\n\nWho is in the wrong? AUTHOR, OTHER, EVERYBODY, NOBODY or INFO."},
    ]
    inputs = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", enable_thinking=False).to(model.device)
    out = model.generate(input_ids=inputs, max_new_tokens=8, do_sample=False)
    print("sample prediction:", tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
