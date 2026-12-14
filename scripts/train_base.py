"""Train AVA's base brain from scratch and package it as ava/assets (the shipped pretrained weights).

    python scripts/train_base.py

Deterministic (seed 42, CPU). Writes:
  ava/assets/base_model.npz       transformer + O-LoRA + cosine head + EWC/router state
  ava/assets/base_registry.json   intent id -> skill name
  ava/assets/base_meta.json       brain version the weights belong to
  results/ava_base_eval.json      accuracy on the held-out phrasings in data/ava_eval_unseen.json
"""
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ava.brain import Brain, BRAIN_VERSION, ASSETS  # noqa: E402
from ava.intents import BASE_INTENTS  # noqa: E402


def count_params(engine):
    shared = sum(int(np.prod(p.shape)) for _, p in engine.named_shared_params())
    lora = sum(int(np.prod(ad[k].shape)) for _, layer in engine.encoder.lora_layers()
               for ad in layer.adapters.values() for k in ("A", "B"))
    return shared, lora


def main():
    with tempfile.TemporaryDirectory() as tmp:
        brain = Brain(Path(tmp))
        t0 = time.time()
        brain.sleep()
        train_s = time.time() - t0
        ASSETS.mkdir(exist_ok=True)
        shutil.copyfile(brain.model_path, ASSETS / "base_model.npz")
        shutil.copyfile(brain.dir / "registry.json", ASSETS / "base_registry.json")
        (ASSETS / "base_meta.json").write_text(json.dumps({"version": BRAIN_VERSION}, indent=2))

        evalset = json.loads((ROOT / "data" / "ava_eval_unseen.json").read_text(encoding="utf-8"))
        top1 = top3 = total = 0
        misses = []
        for intent, phrases in evalset.items():
            if intent.startswith("_"):
                continue
            for q in phrases:
                p = brain.predict(q)
                total += 1
                top1 += p.intent == intent
                top3 += intent in [a for a, _ in p.alternatives]
                if p.intent != intent:
                    misses.append({"text": q, "expected": intent, "got": p.intent, "confidence": round(p.confidence, 3)})
        shared, lora = count_params(brain.engine)
        report = {
            "brain_version": BRAIN_VERSION,
            "intents": len(BASE_INTENTS),
            "training_phrases": sum(len(v) for v in BASE_INTENTS.values()),
            "parameters_shared": shared,
            "parameters_lora": lora,
            "train_seconds_cpu": round(train_s, 1),
            "heldout_samples": total,
            "heldout_top1_accuracy": round(top1 / total, 4),
            "heldout_top3_accuracy": round(top3 / total, 4),
            "misses": misses,
        }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "ava_base_eval.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "misses"}, indent=2))


if __name__ == "__main__":
    main()
