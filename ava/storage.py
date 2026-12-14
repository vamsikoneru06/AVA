"""Local JSON storage for AVA (everything lives in ~/.ava, nothing leaves your machine)."""
import json
import os
from pathlib import Path

COLLECTIONS = ("todos", "reminders", "notes", "expenses")


def ava_home() -> Path:
    home = Path(os.environ.get("AVA_HOME") or Path.home() / ".ava")
    home.mkdir(parents=True, exist_ok=True)
    return home


class Store:
    """A single JSON document with list collections, a habits map and config."""

    def __init__(self, path: Path = None):
        self.path = Path(path) if path else ava_home() / "data.json"
        self.data = {c: [] for c in COLLECTIONS}
        self.data.update({"habits": {}, "config": {}, "next_id": 1})
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                self.data.update(json.load(f))

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)

    def add(self, collection: str, item: dict) -> dict:
        item = {"id": self.data["next_id"], **item}
        self.data["next_id"] += 1
        self.data[collection].append(item)
        self.save()
        return item

    def items(self, collection: str):
        return self.data[collection]

    def find(self, collection: str, item_id: int):
        return next((it for it in self.data[collection] if it["id"] == item_id), None)

    def remove(self, collection: str, item_id: int) -> bool:
        before = len(self.data[collection])
        self.data[collection] = [it for it in self.data[collection] if it["id"] != item_id]
        if len(self.data[collection]) != before:
            self.save()
            return True
        return False

    @property
    def habits(self) -> dict:
        return self.data["habits"]

    @property
    def config(self) -> dict:
        return self.data["config"]
