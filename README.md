# Learning Human Moral Judgments from Reddit

**Can a language model predict the verdict r/AmItheAsshole gives a story — and what does it
take to make one actually learn?** Three controlled experiments on 9,000 Reddit posts,
ending in a confirmed root-cause diagnosis of why fine-tuning silently fails on
imbalanced data.

---

## TL;DR — the three-experiment arc

| # | Experiment | Hypothesis tested | Outcome |
|---|---|---|---|
| **A** | 5-way classification (NTA/YTA/ESH/NAH/INFO), naive training | baseline: can models predict verdicts? | Models **collapsed to "always NTA"** — accuracy looked fine (0.66) but was indistinguishable from the majority cheat |
| **B** | binary YTA vs NTA (rare classes removed) | *"too many rare classes cause the collapse"* | **Refuted.** Collapse persisted at a 74:26 split — every supervised model answered NTA for all 1,184 test posts |
| **C** | binary + **class-balanced training** (weighted CE / minority oversampling) | *"the unweighted training objective is the root cause"* | **Confirmed.** Same data, same models — only the objective changed: LoRA macro-F1 **0.4266 → 0.5768**, YTA recall **0.000 → 0.574** |

> **Finding:** the failure was never the data. Unweighted training makes "always predict
> the majority" a near-optimal strategy; change the incentives, and the same model learns.

## The metric lesson (why accuracy was lying)

66–74% of all posts receive the same verdict (NTA). A model that reads nothing and
answers "NTA" every time scores **0.66–0.74 accuracy** — and in Experiments A and B our
trained models did *exactly that*, matching the cheat score to 4 decimal places.

So the project evaluates with what actually measures learning:

- **macro-F1** — does it catch *both* verdicts, not just the common one?
- **log-loss / Brier** — does its *confidence* carry information?
- **paired bootstrap (2,000 resamples)** — is any gain statistically real?

### Final results — Experiment C (binary test set, n=1,184, floor = 0.4266 macro-F1)

| Model | Accuracy | Macro-F1 | YTA recall | Log-loss ↓ |
|---|---|---|---|---|
| Majority / class-prior baseline | 0.7441 | 0.4266 | 0.000 | — / 0.5687 |
| BERT-base-uncased, weighted CE | 0.7314 | **0.5198** | 0.132 | 0.7885 |
| Qwen3-0.6B zero-shot | 0.2593 | 0.2221 | 0.934 | 1.0628 |
| **Qwen3-0.6B LoRA, balanced** | 0.6225 | **0.5768** 🥇 | **0.574** | 0.6364 |

- ✅ Pre-registered success criteria (written *before* the run) met by both models
- ✅ Fine-tuned ≫ zero-shot: Δ macro-F1 **+0.355**, 95% CI **[+0.323, +0.385]**, p ≈ 0.000
- ✅ Replicated on validation *and* test splits, in two different models with two
  different balancing techniques
- ⚠️ Honest trade-off: accuracy drops below the floor because the model now *takes risks*
  catching YTA (its weighted-F1 still beats the baseline, 0.6447 vs 0.6349)

Full tables and figures per experiment: [`EXPERIMENTS.md`](EXPERIMENTS.md).

## Do the models read, or match patterns? — two manual probes

Besides the 1,184-post exam, we probed both trained models with original stories
(`ask_model.py`, exact evaluation-time prompt & scoring):

**Probe 1 — money vs. friendship** (trip deposit kept after a friend cancelled):
human verdict **YTA**; BERT said **NTA 96.7%**; LoRA said **NTA 59.3% / YTA 40.7%** —
genuinely torn. The models followed the *plot* ("friend bailed on me"), the human read the
*attitude* ("chasing money, left on read"). BERT's answer reflects its measured YTA-shyness
(recall 0.132).

**Probe 2 — cheating wrapped in sympathy** (dating another girl while claiming one's
girlfriend is terminally ill): the models **disagreed with each other** — BERT bought the
noble framing (**NTA 70.2%**), LoRA caught the behavior under the narration
(**YTA 59.3%**). One post is vibes, not accuracy — but the disagreement pattern matches
the quantitative picture: BERT matches surface templates confidently, LoRA weighs behavior
and hedges on ambiguity.

Reproduce: `.venv/bin/python ask_model.py test_story.txt`

## Repository map

```
aita_experiments.ipynb          Experiment A (5-way) — executed, all results in results/
aita_binary_experiment.ipynb    Experiment B (binary)  -> results/binary/
aita_weighted_experiment.ipynb  Experiment C (balanced, branch experiment-c-class-weights)
                                 -> results/weighted/
EXPERIMENTS.md                  A/B/C methods, numbers, verdicts (the experiments log)
ask_model.py + test_story*.txt  interactive probing (Option-1 "ask the models")
mission_status.json             engineering log: 40 timestamped entries (incl. 5 failed
                                 runs, root-caused, and the self-healing supervisor)
run_*.sh / supervisor_*.sh      hardened execution (resume + retry + setsid isolation)
```

Branches: `main` = Experiments A+B · `experiment-c-class-weights` = + Experiment C.

## Reproduce

```bash
python3.11 -m venv .venv && pip install -r requirements.txt   # pinned: torch 2.14.1,
                                                              # transformers 5.17.0, unsloth 2026.11.13
jupyter nbconvert --to notebook --execute --inplace aita_experiments.ipynb
```
Hardware: Apple M5 (16 GB), MPS + MLX backends; seed 42 throughout; splits
stratified 70/15/15. Experiment C: `./run_c.sh` on its branch.

## Limitations (short version — full discussion in notebook §11)

- **Hard labels only** — no per-post vote distributions, so human disagreement/ambiguity
  (NAH, ESH) can't be modeled, only approximated
- **Single seed** — gains are large and replicate across models/splits, but run-to-run
  variance is unmeasured
- **Balancing trades calibration for discrimination** — balanced models' log-loss is worse
  than the class-prior baseline (probabilities shift toward the balanced training prior)
- **Small models** (0.6B / 110M) and one dataset (Reddit English, AITA-specific framing)
- **Manual probes are anecdotes**, not evaluation — quantitative claims rest on the
  1,184-post held-out test set only
