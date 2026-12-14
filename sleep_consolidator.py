"""Standalone Sleep-Mode GPU Consolidator for nightly/scheduled runs on RTX 4090."""
import os
from ava.core.assistant_v2 import ContinualAssistantV2

CKPT_PATH = "checkpoints/assistant_v2.npz"


def main():
    assistant = ContinualAssistantV2(prefer_gpu=True)
    if os.path.exists(CKPT_PATH):
        assistant.load_checkpoint(CKPT_PATH)
    print("Device:", assistant.backend.device_info())
    reports = assistant.sleep_consolidate_from_store(epochs=60)
    if not reports:
        print("No unconsolidated interactions found in data/user_interactions.jsonl.")
        return
    assistant.save_checkpoint(CKPT_PATH)
    print("Sleep consolidation complete:")
    for r in reports:
        print(" ", r)


if __name__ == "__main__":
    main()