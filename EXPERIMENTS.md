# Experiments log — learning moral judgments from r/AmItheAsshole

Three experiments, one question: **can a model predict the verdict humans gave —
and what actually stops it from learning?**

Data: 9,000 posts, hard final verdicts only. Splits are stratified (70/15/15, seed 42).
All experiments share the same evaluation pipeline (integer-encoded labels, macro-F1,
log-loss, Brier, paired bootstrap with 2,000 resamples).

---

## Experiment A — 5-way classification (`aita_experiments.ipynb`, `main`)

Classes: NTA 66.0% · YTA 22.7% · NAH 7.6% · ESH 3.1% · INFO 0.5%
Majority floor: **0.6604 accuracy / 0.1591 macro-F1** (test, n=1,334)

| Model | Accuracy | Macro-F1 | Log-loss ↓ |
|---|---|---|---|
| Majority / class-prior baseline | 0.6604 | 0.1591 | 12.24 / 0.943 |
| BERT-base-uncased (grid A/B/C, best by val F1 = **B**) | 0.6319 | **0.2119** | 0.979 |
| Qwen3-0.6B zero-shot | 0.1859 | 0.0889 | 2.693 |
| Qwen3-0.6B LoRA (2.3M trainable) | 0.6604 | 0.1591 | **0.922** |

**Findings**
- Accuracy is misleading on this data: the lazy majority guess scores 0.66.
- BERT beats the floor on macro-F1 (0.212 vs 0.159) → real minority-class learning.
- LoRA hard predictions collapse to all-NTA, but its **probabilities are the best of any
  model** (lowest log-loss/Brier) → learned calibration, not the decision boundary.
- Fine-tuned ≫ zero-shot: Δ macro-F1 **+0.0702**, 95% CI [+0.0567, +0.0833], p ≈ 0.000.

**Diagnosis:** extreme class imbalance creates a shortcut ("always NTA") that unweighted
training never punishes.

---

## Experiment B — binary YTA vs NTA (`aita_binary_experiment.ipynb`, `main`)

**Hypothesis (external):** the 3 rare classes (ESH/NAH/INFO, 11% of data) caused the
collapse. Remove them → 74.4/25.6 split → training must show gains.
Majority floor: **0.7441 / 0.4266** (test, n=1,184)

| Model | Accuracy | Macro-F1 | Log-loss ↓ |
|---|---|---|---|
| Majority / class-prior baseline | 0.7441 | 0.4266 | 9.22 / 0.5687 |
| BERT-base-uncased (config B) | 0.7441 | 0.4266 | 0.5703 |
| Qwen3-0.6B zero-shot (2-option prompt) | 0.2593 | 0.2221 | 1.0628 |
| Qwen3-0.6B LoRA | 0.7441 | 0.4266 | **0.5634** |

**Result: hypothesis REFUTED.** Every supervised model still predicted NTA for
**all 1,184** test posts — the collapse survived the class-count reduction.
LoRA remains the only model beating the class-prior on log-loss (0.5634 < 0.5687) and
Brier (0.3768). Zero-shot is inverted (always blames the author).

**Refined diagnosis:** the number of classes was never the cause. The **unweighted
training objective** is: predicting the majority for free always beats learning.

---

## Experiment C — class-balanced training (`aita_weighted_experiment.ipynb`, this branch)

**Hypothesis:** fixing the *objective* (not the data) removes the shortcut.
Everything is held identical to B (same split, seed, config B, prompt, evaluation) —
only the training approach changes:

| Component | Experiment B (unchanged →) | Experiment C (this branch) |
|---|---|---|
| Results dir | `results/binary/` | `results/weighted/` |
| BERT training | plain `Trainer`, unweighted CE | **`WeightedTrainer`** — inverse-frequency class weights (`N / K·n_c`), YTA mistakes cost ~2.9× NTA mistakes |
| LoRA fine-tune data | natural 74:26 | **oversampled to 50:50** (minority duplicated; val/test untouched) — Unsloth's `MLXTrainingConfig` exposes no class-weight option (verified against installed fields) |
| BERT grid | config B | config B (identical) |
| Eval / prompt / split | — | identical to B |

**Success criteria (pre-registered):**
- BERT & LoRA macro-F1 **> 0.4266** (the all-NTA floor) with **YTA recall > 0**, and
- ideally accuracy remains competitive (some accuracy loss is *expected and acceptable* —
  that is the classic precision/recall trade-off, not a failure)

### ✅ Result (2026-12-29 22:29 — attempt 1, rc=0, 41/41 cells, 0 errors)

| Model | Accuracy | Macro-F1 | YTA recall | Log-loss ↓ |
|---|---|---|---|---|
| Majority / class-prior baseline | 0.7441 | 0.4266 | 0.000 | 9.22 / 0.5687 |
| BERT (weighted CE) | 0.7314 | **0.5198** ✅ | 0.132 ✅ | 0.7885 |
| Qwen3-0.6B zero-shot | 0.2593 | 0.2221 | 0.934 | 1.0628 |
| **Qwen3-0.6B LoRA (balanced)** | 0.6225 | **0.5768** 🥇 ✅ | **0.574** | 0.6364 |

**Both pre-registered criteria MET by both models → hypothesis CONFIRMED:**
the unweighted objective — not the class count — was the root cause of the collapse.

- LoRA: macro-F1 **0.5768 vs floor 0.4266 (+0.150)**; YTA recall **0.574** (B: 0.000);
  also beats the baseline on *weighted*-F1 (0.6447 vs 0.6349) — only plain accuracy
  sits below the floor, the classic and expected precision/recall trade-off.
- Fine-tuned ≫ zero-shot: Δ macro-F1 **+0.3547**, 95% CI [+0.3230, +0.3853], p ≈ 0.000
  (vs B's +0.2046 — balancing roughly doubled the learnable gap).
- Known side-effect worth writing up: both balanced models have *worse* log-loss than the
  class-prior baseline (0.64 / 0.79 vs 0.5687) — oversampling/w-CE shift predicted
  probabilities toward the training (balanced) prior: **discrimination ↑, calibration ↓**.

**Full arc:** A (naive, collapsed) → B (class-count hypothesis, refuted) → C (objective
fix, confirmed). Root cause isolated with two controlled experiments.

---

## Manual probes (Option-1 "ask the models")

`ask_model.py` feeds an original story through the **exact** evaluation prompt and scoring
(same answer tokens, same softmax) used for `results/weighted/`. Two probes run:

| Probe | Human verdict | BERT (weighted) | Qwen LoRA | Reading |
|---|---|---|---|---|
| Trip deposit kept after friend cancelled (`test_story.txt`) | **YTA** | NTA **96.7%** | NTA 59.3% / YTA 40.7% | Models followed the *plot* ("friend bailed"), the human followed the *attitude* ("money obsession"). BERT's certainty matches its measured YTA-shyness (R=0.132); LoRA hedged — appropriate for an ambiguous post |
| Cheating wrapped in sympathy (`test_story2.txt`) | — (held out for the reader) | NTA **70.2%** | **YTA 59.3%** | Models **disagree with each other**: BERT bought the noble self-narration, LoRA weighed the actual behavior — consistent with their quantitative profiles (template-matcher vs. behavior-weighter) |

One post = vibes, not accuracy; all quantitative claims rest on the held-out 1,184-post
test set. The probes exist to *interpret* the numbers, not replace them.

```bash
.venv/bin/python ask_model.py test_story.txt
```

**How to run** (from this branch):

```bash
./run_c.sh            # supervisor-guarded, in-place execution
```
