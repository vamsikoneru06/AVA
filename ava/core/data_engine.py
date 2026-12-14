"""User-defined intent registry, JSONL interaction logger, and local augmenter."""
import os
import json
import time
import random


class IntentRegistry:
    """
    Stores user-defined intents, domains, and optional local actions in JSON.
    Supports dynamic class-incremental expansion at any time.
    """

    def __init__(self, path: str = "data/intent_registry.json"):
        self.path = path
        self.intents = {}  # str(intent_id) -> {"name": str, "domain": str, "action": str}
        if os.path.exists(self.path):
            self.load()

    def load(self):
        with open(self.path, "r", encoding="utf-8") as f:
            self.intents = json.load(f)

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.intents, f, indent=2)

    @property
    def num_classes(self) -> int:
        return len(self.intents)

    def get_id_by_name(self, name: str):
        for k, meta in self.intents.items():
            if meta["name"] == name:
                return int(k)
        return None

    def get_meta(self, intent_id: int) -> dict:
        return self.intents[str(intent_id)]

    def register(self, name: str, domain: str, action: str = "") -> int:
        existing = self.get_id_by_name(name)
        if existing is not None:
            return existing
        new_id = self.num_classes
        self.intents[str(new_id)] = {
            "name": name,
            "domain": domain,
            "action": action,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.save()
        return new_id

    def list_domains(self):
        return sorted(set(m["domain"] for m in self.intents.values()))


class InteractionStore:
    """Append-only JSONL store for real user commands and Wake-mode corrections."""

    def __init__(self, path: str = "data/user_interactions.jsonl"):
        self.path = path
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)

    def log(self, text: str, intent_id: int, domain: str, source: str = "user", consolidated: bool = False):
        rec = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "text": text,
            "intent_id": int(intent_id),
            "domain": domain,
            "source": source,
            "consolidated": bool(consolidated),
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def read_all(self):
        if not os.path.exists(self.path):
            return []
        rows = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def mark_all_consolidated(self):
        rows = self.read_all()
        for r in rows:
            r["consolidated"] = True
        with open(self.path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


class LocalTextAugmenter:
    """
    Lightweight local data augmenter so 8-15 real user examples per custom intent
    expand cleanly into robust training batches during Sleep consolidation.
    """

    PREFIXES = ["", "please ", "hey ", "can you ", "quick ", "run ", "need to "]
    SUFFIXES = ["", " now", " please", " asap", " for me", " right now"]

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def augment_one(self, text: str) -> str:
        words = text.split()
        # Random word dropout (preserve at least 2 words)
        if len(words) > 3 and self.rng.random() < 0.30:
            drop_i = self.rng.randrange(len(words))
            words = words[:drop_i] + words[drop_i + 1 :]
        # Random adjacent swap
        if len(words) > 3 and self.rng.random() < 0.20:
            i = self.rng.randrange(len(words) - 1)
            words[i], words[i + 1] = words[i + 1], words[i]
        out = " ".join(words)
        p = self.rng.choice(self.PREFIXES) if self.rng.random() < 0.5 else ""
        s = self.rng.choice(self.SUFFIXES) if self.rng.random() < 0.5 else ""
        return f"{p}{out}{s}".strip()

    def augment_dataset(self, texts, labels, multiplier: int = 4):
        aug_texts = list(texts)
        aug_labels = list(labels)
        for t, y in zip(texts, labels):
            for _ in range(multiplier):
                aug_texts.append(self.augment_one(t))
                aug_labels.append(y)
        return aug_texts, aug_labels