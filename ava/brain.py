"""AVA's brain: the from-scratch continual-learning transformer (ava.core) wrapped for daily use.

Wake  - corrections and newly taught skills take effect instantly through Hebbian fast weights.
Sleep - `ava sleep` consolidates everything you taught into the transformer weights
        (Orthogonal LoRA per domain + Online EWC + replay), then clears the fast weights.
"""
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .core.assistant_v3 import ContinualAssistantV3
from .intents import BASE_INTENTS

BRAIN_VERSION = "1"  # bump whenever BASE_INTENTS change so existing installs retrain
BASE_DOMAIN, CUSTOM_DOMAIN = "daily", "custom"
CONFIDENT = 0.55
FAST_WEIGHT_ETA = 6.0
ASSETS = Path(__file__).parent / "assets"


@dataclass
class Prediction:
    intent: str
    confidence: float
    uncertain: bool
    alternatives: list = field(default_factory=list)  # [(intent, probability), ...]


class Brain:
    def __init__(self, home: Path):
        self.dir = Path(home) / "brain"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.dir / "model.npz"
        self.meta_path = self.dir / "meta.json"
        self.custom_path = self.dir / "custom_skills.json"
        self.learned_path = self.dir / "learned.jsonl"
        self.engine = None

    # ------------------------------------------------------------------ files
    def _read_json(self, path, default):
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return default

    def _write_json(self, path, obj):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)

    def custom_skills(self) -> dict:
        return self._read_json(self.custom_path, {})

    def learned(self) -> list:
        if not self.learned_path.exists():
            return []
        with open(self.learned_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _write_learned(self, rows):
        with open(self.learned_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _new_engine(self):
        engine = ContinualAssistantV3(
            prefer_gpu=os.environ.get("AVA_GPU") == "1",  # optional CuPy/CUDA: pip install ava-assistant[gpu]
            registry_path=str(self.dir / "registry.json"),
            interactions_path=str(self.dir / "interactions.jsonl"),
        )
        # Stronger Hebbian write than the research default (3.5) so a single correction
        # reliably overrides the slow weights for that phrase and its paraphrases.
        engine.fast_weights.eta = FAST_WEIGHT_ETA
        return engine

    def _save(self, new_skills=(), consolidated=False):
        """Checkpoint the weights; remember which taught skills still await sleep."""
        waiting = set() if consolidated else set(self._read_json(self.meta_path, {}).get("new_skills", []))
        self.engine.save_checkpoint(str(self.model_path))
        self._write_json(self.meta_path, {"version": BRAIN_VERSION, "new_skills": sorted(waiting | set(new_skills))})

    # ------------------------------------------------------------------ lifecycle
    def needs_training(self) -> bool:
        meta = self._read_json(self.meta_path, {})
        return not self.model_path.exists() or meta.get("version") != BRAIN_VERSION

    def _install_pretrained(self) -> bool:
        """Copy the pretrained base weights shipped with AVA (built by scripts/train_base.py)."""
        meta = self._read_json(ASSETS / "base_meta.json", {})
        if meta.get("version") != BRAIN_VERSION or self.custom_skills() or self.learned():
            return False
        shutil.copyfile(ASSETS / "base_model.npz", self.model_path)
        shutil.copyfile(ASSETS / "base_registry.json", self.dir / "registry.json")
        self._write_json(self.meta_path, {"version": BRAIN_VERSION, "new_skills": []})
        return True

    def load(self):
        if self.needs_training() and not self._install_pretrained():
            self.sleep()
        else:
            self.engine = self._new_engine()
            self.engine.load_checkpoint(str(self.model_path))
        return self

    def pending(self) -> int:
        """How many wake-time lessons are waiting to be consolidated by sleep."""
        waiting_skills = self._read_json(self.meta_path, {}).get("new_skills", [])
        return sum(1 for r in self.learned() if not r.get("consolidated")) + len(waiting_skills)

    def sleep(self) -> dict:
        """Consolidate base skills + everything learned into fresh transformer weights."""
        for name in ("registry.json", "interactions.jsonl"):
            (self.dir / name).unlink(missing_ok=True)
        eng = self._new_engine()
        data = {BASE_DOMAIN: ([], []), CUSTOM_DOMAIN: ([], [])}

        def add(domain, iid, texts):
            data[domain][0].extend(texts)
            data[domain][1].extend([iid] * len(texts))

        for name, examples in BASE_INTENTS.items():
            add(BASE_DOMAIN, eng.register_intent(name, domain=BASE_DOMAIN), examples)
        for name, skill in self.custom_skills().items():
            add(CUSTOM_DOMAIN, eng.register_intent(name, domain=CUSTOM_DOMAIN, action=skill["command"]),
                skill["examples"])
        rows = self.learned()
        for row in rows:
            iid = eng.registry.get_id_by_name(row["intent"])
            if iid is not None:
                add(eng.registry.get_meta(iid)["domain"], iid, [row["text"]])

        reports = []
        for domain, (texts, labels) in data.items():
            if texts:
                reports.append(eng.learn_domain_phase(texts, labels, domain_id=domain, epochs=36))
        self.engine = eng
        self._write_learned([{**r, "consolidated": True} for r in rows])
        self._save(consolidated=True)
        return {"intents": eng.registry.num_classes, "lessons": len(rows), "reports": reports}

    # ------------------------------------------------------------------ wake
    def predict(self, text: str) -> Prediction:
        key = " ".join(text.lower().split())
        for row in reversed(self.learned()):  # a phrase you corrected yourself is trusted exactly
            if " ".join(row["text"].lower().split()) == key:
                return Prediction(row["intent"], 1.0, False, [(row["intent"], 1.0)])
        out = self.engine.predict_task_free([text], include_fast_weights=True, check_ood=True)
        probs = out["probs"][0]
        order = np.argsort(-probs)[:3]
        names = [self.engine.registry.get_meta(int(i))["name"] for i in order]
        conf = float(probs[order[0]])
        uncertain = bool(out["ood_decisions"][0].is_ood) or conf < CONFIDENT
        return Prediction(names[0], conf, uncertain, [(n, float(probs[i])) for n, i in zip(names, order)])

    def correct(self, text: str, intent: str):
        """One-shot Hebbian update: the very next similar phrase goes to `intent`."""
        self.engine.one_shot_correct(text, intent)
        self._write_learned(self.learned() + [{"text": text, "intent": intent, "consolidated": False}])
        self._save()

    def teach(self, name: str, command: str, examples: list):
        skills = self.custom_skills()
        skills[name] = {"command": command, "examples": list(examples)}
        self._write_json(self.custom_path, skills)
        if self.engine.registry.get_id_by_name(name) is None:
            self.engine.register_intent(name, domain=CUSTOM_DOMAIN, seed_examples=list(examples), action=command)
        else:
            for ex in examples:
                self.engine.one_shot_correct(ex, name)
        self._save(new_skills=[name])

    def forget(self, name: str) -> bool:
        skills = self.custom_skills()
        if name not in skills:
            return False
        del skills[name]
        self._write_json(self.custom_path, skills)
        self._write_learned([r for r in self.learned() if r["intent"] != name])
        self.sleep()
        return True

    def command_for(self, intent: str):
        return self.custom_skills().get(intent, {}).get("command")
