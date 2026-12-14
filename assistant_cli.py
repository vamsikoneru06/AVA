"""Interactive Wake-Sleep Continual-Learning Personal Assistant CLI."""
import os
import sys
from ava.core.assistant_v2 import ContinualAssistantV2

CKPT_PATH = "checkpoints/assistant_v2.npz"


def main():
    assistant = ContinualAssistantV2(prefer_gpu=True)
    if os.path.exists(CKPT_PATH):
        assistant.load_checkpoint(CKPT_PATH)
        print(f"Loaded checkpoint from {CKPT_PATH}")

    info = assistant.backend.device_info()
    print("=" * 68)
    print("Continual-Learning Personal Assistant v2 (Task-Free, Weight-Updating)")
    print(f"Device : {info['device_name']} ({info['backend']})")
    print(f"Intents: {assistant.registry.num_classes} registered | Domains: {assistant.registry.list_domains()}")
    print("Commands:")
    print("  /new <intent_name> <domain> [example phrase]  -> Define a brand-new intent")
    print("  /correct <intent_name>                        -> One-shot Wake correction on last input")
    print("  /sleep                                        -> Run Sleep GPU consolidation & save")
    print("  /status                                       -> Show intents, domains & GPU info")
    print("  /quit                                         -> Save & exit")
    print("=" * 68)

    last_text = None
    while True:
        try:
            user_in = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_in:
            continue

        if user_in == "/quit":
            assistant.save_checkpoint(CKPT_PATH)
            print(f"Saved weights to {CKPT_PATH}. Goodbye.")
            break

        if user_in == "/status":
            print("Device :", assistant.backend.device_info())
            print("Domains:", assistant.registry.list_domains())
            for k, v in assistant.registry.intents.items():
                print(f"  [{k}] {v['name']} (domain={v['domain']}, action={v['action']!r})")
            continue

        if user_in.startswith("/new "):
            parts = user_in.split(" ", 3)
            if len(parts) < 3:
                print("Usage: /new <intent_name> <domain> [seed example phrase]")
                continue
            intent_name, domain = parts[1], parts[2]
            seeds = [parts[3]] if len(parts) == 4 else []
            iid = assistant.register_intent(intent_name, domain=domain, seed_examples=seeds)
            print(f"[WAKE] Registered intent '{intent_name}' (id={iid}, domain={domain}).")
            continue

        if user_in.startswith("/correct "):
            if last_text is None:
                print("No previous utterance to correct.")
                continue
            target_name = user_in.split(" ", 1)[1].strip()
            iid = assistant.one_shot_correct(last_text, target_name)
            print(f"[WAKE] One-shot Hebbian weight update applied: '{last_text}' -> {target_name} (id={iid}).")
            continue

        if user_in == "/sleep":
            print("[SLEEP] Running Orthogonal LoRA + EWC + Replay consolidation...")
            reports = assistant.sleep_consolidate_from_store(epochs=55)
            assistant.save_checkpoint(CKPT_PATH)
            print("[SLEEP] Done:", reports)
            continue

        # Standard Wake-mode task-free inference
        last_text = user_in
        if assistant.head.num_classes == 0:
            print("No intents registered yet. Use: /new <intent_name> <domain> <example phrase>")
            continue

        preds, probs, domains = assistant.predict_task_free([user_in])
        pid = int(preds[0])
        conf = float(probs[0, pid])
        meta = assistant.registry.get_meta(pid)
        print(f"Assistant > Intent: {meta['name']} | Routed Domain: {domains[0]} | Confidence: {conf:.2%}")
        if meta.get("action"):
            print(f"            Action: {meta['action']}")
        print("            (If wrong, type: /correct <intent_name>)")


if __name__ == "__main__":
    main()