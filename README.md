# AVA: your offline, self-learning assistant for the terminal

AVA runs your day from the command line: todos, reminders with desktop notifications, notes, expenses, habits and streaks, timers, a calculator, weather, and a morning briefing. You talk to her in plain English.

AVA has no cloud, no API keys and no LLM. Her understanding comes from a **small transformer written from scratch in NumPy** that **updates its own weights as you correct it**. All your data stays in `~/.ava` on your machine.

```text
$ ava remind me to call mom at 6pm
Okay, I'll remind you to call mom — today 6:00 PM.

$ ava spent 250 on groceries
Logged 250 on groceries. This month: 590

$ ava good morning
Good morning, Alex! It's Tuesday, 15 December, 8:02 AM.

Reminders today / overdue:
  • call mom — today 6:00 PM

Open todos (2):
  1. renew passport
  2. book dentist

Habits still to do today: water, workout
Spent today: 0 · this month: 590
```

## Install

**Windows, no Python needed:** download `ava.exe` from the [latest release](https://github.com/vamsikoneru06/AVA/releases/latest), put it in a folder on your `PATH`, and run `ava`.

**Any OS with Python 3.9 or newer:**

```bash
pip install https://github.com/vamsikoneru06/AVA/releases/download/v1.0.0/ava_assistant-1.0.0-py3-none-any.whl
# or, from source:
pip install git+https://github.com/vamsikoneru06/AVA.git
```

The only dependency is NumPy. The pretrained brain ships inside the package, so AVA answers instantly from the first run.

## Daily use

Type `ava` with no arguments for chat mode, or `ava <anything>` for a single command. If you start with a keyword (`todo`, `remind`, `note`, `spent`, `habit`, `timer`, `calc`, `weather`, `today`…), the command is routed exactly. Anything else goes through AVA's neural network.

| Skill | Examples |
| :--- | :--- |
| Daily briefing | `ava today` · "good morning" · "what's my day look like" |
| Todos | `ava todo buy milk` · `ava todos` · `ava done 2` · "add renew passport to my list" · "i finished the milk" |
| Reminders | `ava remind me to stretch in 20 minutes` · "…at 6pm" · "…tomorrow at 9" · "…on friday" · `ava reminders` · `ava remind done 1` |
| Notifications | `ava watch` keeps running and pops a desktop notification (Windows toast, macOS or Linux) when a reminder is due |
| Notes | `ava note the gate code is 4521` · `ava notes gate` · "find my note about the key" |
| Expenses | `ava spent 250 on groceries` · "taxi cost me 300" · `ava expenses` · "how much did I spend on food this week" |
| Habits | `ava habit add water` · "I drank water" · "did my workout" · `ava habits` (streaks and a 7-day view) |
| Timer | `ava timer 25 minutes` · `ava pomodoro` |
| Calculator | `ava calc 18% of 64` · "what is (12 + 8) * 3" · "square root of 144" |
| Time and weather | `ava time` · `ava days until 2027-01-01` · `ava weather in london` |
| Undo | `ava undo` reverses the last thing AVA added |
| Personalise | `ava config name Alex` · `ava config city Hyderabad` · `ava config currency ₹` |

## AVA learns from you

| Command | What happens in the network |
| :--- | :--- |
| `ava wrong` (or `/wrong` in chat) | AVA misunderstood you. You pick the right skill, she undoes the mistake, and she writes the correction into her **Hebbian fast weights**. That phrase and its paraphrases are handled correctly from then on. |
| an unsure answer | When the energy-based out-of-distribution gate or a low confidence flags a request, AVA asks "did you mean…?" and learns from your choice. |
| `ava teach NAME "COMMAND" "phrase" ["phrase" …]` | Teaches a brand-new skill. The output head grows a new class (weight imprinting) and the skill works immediately. Example: `ava teach open_mail "start https://mail.google.com" "open my email" "check my inbox"` |
| `ava sleep` | Consolidates everything you taught into the transformer weights, with one Orthogonal LoRA adapter per domain, Online EWC and replay. It takes about 30 s on a laptop CPU. |
| `ava skills` · `ava forget NAME` · `ava status` | Inspect your taught skills, remove one, or see AVA's state. |

Taught commands always ask for confirmation before they run. You can turn that off with `ava config confirm_commands off`.

## Under the hood: a neural network built from scratch

Everything is implemented with nothing but NumPy (and optional CuPy on a GPU). There is no PyTorch, TensorFlow or scikit-learn, and no pretrained embeddings.

```
text ─► subword + positional hashing tokenizer (no fixed vocabulary)
     ─► 2-layer RoPE Transformer encoder (d=64, 4 heads) + Orthogonal LoRA adapters per domain
     ─► cosine-normalised, dynamically expanding output head (weight imprinting for new skills)
     ─► + Hebbian fast-weight memory  M ← γM + η·k·eᵧᵀ   (wake: instant one-shot corrections)
     ─► prototype router (Mahalanobis) + energy-based OOD gate  ("did you mean…?")
sleep: Online EWC (Fisher) + DER++ replay + forgetting safety gate with rollback
```

| Piece | File |
| :--- | :--- |
| Transformer encoder, RoPE attention, AdamW, analytic backprop | `ava/core/encoder.py` |
| Orthogonal LoRA (SVD subspace locking) | `ava/core/encoder.py`, `ava/core/orthogonal_lora.py` |
| Online EWC, balanced replay, Hebbian fast weights, safety gate | `ava/core/consolidation.py` |
| Task-free router and OOD detection | `ava/core/router.py` |
| Wake/sleep engine | `ava/core/assistant_v3.py` |
| AVA's use of the engine | `ava/brain.py` |
| Shipped pretrained weights (≈186k parameters, 2.4 MB) | `ava/assets/base_model.npz` |
| Training data and held-out eval set | `ava/intents.py`, `data/ava_eval_unseen.json` |

**Results**
- AVA base model: **92% top-1** and **97% top-3** accuracy on held-out phrasings it never saw (`results/ava_base_eval.json`). See [the model card](docs/MODEL_CARD.md).
- 5-phase class-incremental continual-learning stress test (`tests/test_v3_suite.py`): a naive network and EWC alone both forget every earlier phase (average 20%, BWT −100%). The v3 hybrid keeps **100% average accuracy with 0% backward transfer**, plus 96.9% task-free router accuracy.
- Gradients are verified against FP64 finite differences for every trainable tensor (max error < 1e-5).

The maths, from catastrophic forgetting to EWC, LoRA and fast weights, is in [docs/PROBLEM_ANALYSIS_AND_ARCHITECTURE.md](docs/PROBLEM_ANALYSIS_AND_ARCHITECTURE.md). The `notebooks/` folder walks through the forgetting demo, the SVD and orthogonality maths, and interactive wake/sleep training.

## Development

```bash
pip install -e ".[dev]"            # add [gpu] for CuPy, [research] for the notebooks
python -m pytest tests/test_ava.py tests/test_v3_suite.py
python tests/test_v3_suite.py      # also runs the full 5-phase benchmark
python scripts/train_base.py       # retrain the shipped weights and re-run the held-out eval
```

Set `AVA_HOME` to keep data somewhere other than `~/.ava`. Set `AVA_GPU=1` to train on CUDA through CuPy.

### Building the release artifacts

```bash
python -m build                                         # wheel + sdist
pyinstaller --onefile --name ava --add-data "ava/assets;ava/assets" scripts/ava_exe.py   # ava.exe
```

## License

[MIT](LICENSE) © 2026 Vamsi Koneru
