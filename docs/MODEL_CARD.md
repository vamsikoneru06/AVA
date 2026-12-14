# Model card: AVA base brain (v1)

## What it is
AVA's base brain is a small intent classifier written from scratch. It maps one line of everyday English (for example "remind me to call mom at 6pm") to one of AVA's 17 built-in skills, or to a skill the user has taught. The numbers it needs, such as times, amounts, task text and cities, are pulled out afterwards by deterministic parsers in `ava/skills.py` and `ava/timeparse.py`.

The engine is `ava/core/assistant_v3.py` (`ContinualAssistantV3`). It is implemented in pure NumPy, with optional CuPy for GPUs.

| | |
| :--- | :--- |
| Tokenizer | Subword and positional signed feature hashing (512-dim token features, 1024-dim lexical features). There is no fixed vocabulary, so new words never break it. |
| Encoder | 2-layer pre-LN Transformer with RoPE attention: d_model 64, 4 heads, FFN 128, max 24 tokens |
| Adapters | Orthogonal LoRA, rank 8 and α 12, one adapter per domain (`daily` for built-ins, `custom` for taught skills). Subspaces are locked with an FP64 SVD so domains never overwrite each other. |
| Head | Bias-free, cosine-normalised (scale 12), dynamically expanding. New classes are initialised by weight imprinting. |
| Wake memory | Hebbian fast weights `M ← 0.985·M + η·k̂·eᵧᵀ` with η = 6 (AVA's setting; the research default is 3.5) |
| Routing / OOD | Shrinkage-regularised Mahalanobis prototype router plus an energy score gate, calibrated after each sleep |
| Consolidation | Online EWC (λ 45), class-balanced replay with DER++ logit distillation, a forgetting safety gate with automatic retry and rollback, AdamW (lr 6e-3, wd 2e-4), 36 epochs, ×4 local text augmentation |
| Size | 166,929 shared and 18,944 LoRA parameters (≈186k in total). The checkpoint is 2.4 MB (`ava/assets/base_model.npz`). |

## Training data
There are 228 hand-written phrases across 17 intents (`ava/intents.py`). They contain no personal data and nothing scraped. Training is deterministic (seed 42) and takes about 32 s on a laptop CPU:

```bash
python scripts/train_base.py
```

## Evaluation
The held-out set is 38 phrasings that never appear in training (`data/ava_eval_unseen.json`). Results are in `results/ava_base_eval.json`.

| Metric | Value |
| :--- | :---: |
| Top-1 accuracy | **92.1%** |
| Top-3 accuracy | **97.4%** |

These are the misses:
- "finished my workout" → todo_done (habit_log was expected)
- "calculate 250 plus 375" → expense_add. The CLI now routes the `calculate` keyword directly, so this never reaches the model in practice.
- "will i need a jacket today" → briefing (weather was expected)

The continual-learning engine itself is also stress-tested on a 5-phase, 16-intent class-incremental benchmark (`tests/test_v3_suite.py`):
- a naive network forgets every old phase (BWT −100%)
- the full hybrid keeps 100% average accuracy with 0% BWT and 96.9% task-free routing accuracy

## How it learns after release
- **Wake:** `ava wrong` or picking an option in "did you mean…?" writes a Hebbian fast-weight update. It works instantly and generalises to paraphrases. The exact phrase is also remembered verbatim.
- **Teach:** `ava teach` adds a class to the head through weight imprinting and seeds the fast weights.
- **Sleep:** `ava sleep` retrains the base and custom domains from the shipped phrases plus every lesson you gave, using EWC and replay. After that, the fast weights are cleared.

All of this happens locally in `~/.ava/brain/`.

## Limitations
- The model classifies short commands. It does not generate text or answer general questions; out-of-scope requests get a "did you mean…?" prompt.
- Training data is English only.
- The held-out evaluation is small (38 phrases). Expect occasional misroutes on unusual phrasing. They are cheap to fix with `ava wrong`, and keyword commands (`ava todo …`) are always exact.
- Retraining a domain the engine has already locked would zero its LoRA adapter, because of the orthogonal projection against its own basis. That is why sleep re-consolidates from the full lesson history instead of fine-tuning that domain in place.
