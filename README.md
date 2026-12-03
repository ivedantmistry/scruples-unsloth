# Unsloth Studio / Colab folder — Scruples ethical judgment

Ready-to-train folder for **Unsloth Studio** (or Colab/Kaggle with an NVIDIA GPU). Unsloth
does not run on Apple Silicon/MPS, so train here and copy the resulting LoRA adapter back
into `models/` to evaluate it with the rest of the pipeline.

```
unsloth/
├── data/
│   ├── anecdotes_train.jsonl   8,000 chat examples (messages + gold answer)
│   ├── anecdotes_val.jsonl       500 examples
│   └── anecdotes_test.jsonl      500 examples (same subset the local eval uses, seed 13)
├── studio/
│   └── scruples_qwen3-0.6b_qlora.yaml   config for the Upload button in Unsloth Studio
├── STUDIO.md                     step-by-step recipe for the Unsloth Studio GUI
├── train_unsloth.py              local CUDA training script (same settings as the notebook)
├── scruples_unsloth.ipynb        notebook for Colab / manual runs
└── README.md
```

## In Unsloth Studio
1. Upload this folder (or the notebook + `data/`).
2. Run the notebook top-to-bottom. Default model: `unsloth/Qwen3-0.6B-Base`
   (switch the `MODEL` cell to `unsloth/Qwen3-4B-Instruct-2507` with 4-bit for the "bigger" run).
3. It saves the adapter to `scruples_lora/`.

Deps: `pip install -r requirements.txt` (or just `%pip install -q unsloth` in Colab/Studio —
Unsloth manages torch/transformers/trl versions itself).

## Bring the adapter back home
Copy `scruples_lora/` into `models/scruples-lora-unsloth/` in this project, then:

```bash
python scripts/01_evaluate.py --model Qwen/Qwen3-0.6B \
    --adapter models/scruples-lora-unsloth --limit 500 --tag qwen3-0.6b-unsloth-lora
python scripts/06_dashboard.py   # refresh the dashboard
```

The evaluation prompt/format is identical to the one used locally, so results are directly
comparable with the zero-shot baseline and the LoRA trained on the Mac.
