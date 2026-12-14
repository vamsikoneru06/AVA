"""Interactive Wake-Sleep Continual-Learning Personal Assistant Daemon (v3)."""
import os
import numpy as np
from ava.core.assistant_v3 import ContinualAssistantV3

CKPT_PATH = "checkpoints/assistant_v3.npz"
BACKUP_CKPT_PATH = "checkpoints/assistant_v3_prev.npz"


def print_help():
    print("Commands:")
    print("  /new <intent> <domain> [seed phrase]  -> Register brand-new intent & Wake fast-weight seed")
    print("  /correct <intent>                     -> One-shot Wake Hebbian correction on last utterance")
    print("  /sleep                                -> Run Sleep consolidation (EWC + DER++ + Safety Gate)")
    print("  /eval                                 -> Evaluate task-free accuracy, latency & VRAM on stored data")
    print("  /rollback                             -> Roll back last Sleep consolidation update")
    print("  /status                               -> Show registered intents, domains & GPU VRAM stats")
    print("  /help                                 -> Show this command list")
    print("  /quit                                 -> Save checkpoint & exit")


def main():
    assistant = ContinualAssistantV3(prefer_gpu=True)
    if os.path.exists(CKPT_PATH):
        assistant.load_checkpoint(CKPT_PATH)
        print(f"Loaded v3 checkpoint from {CKPT_PATH}")

    info = assistant.backend.device_info()
    print("=" * 72)
    print("Continual-Learning Personal Assistant v3 (Task-Free RoPE Transformer + O-LoRA)")
    print(f"Device : {info['device_name']} ({info['backend']})")
    print(f"Intents: {assistant.registry.num_classes} | Domains: {assistant.registry.list_domains()}")
    print_help()
    print("=" * 72)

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

        if user_in == "/help":
            print_help()
            continue

        if user_in == "/status":
            print("Device :", assistant.backend.device_info())
            print("Domains:", assistant.registry.list_domains())
            print("Replay :", len(assistant.replay), "samples")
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
            print(f"[WAKE] One-shot Hebbian update applied: '{last_text}' -> {target_name} (id={iid}).")
            continue

        if user_in == "/sleep":
            if os.path.exists(CKPT_PATH):
                assistant.save_checkpoint(BACKUP_CKPT_PATH)
            print("[SLEEP] Running RoPE + Orthogonal LoRA + Online EWC + DER++ consolidation...")
            reports = assistant.sleep_consolidate_from_store(epochs=36)
            if not reports:
                print("[SLEEP] No unconsolidated utterances in data/user_interactions.jsonl.")
                continue
            assistant.save_checkpoint(CKPT_PATH)
            print("[SLEEP] Consolidation complete:")
            for rep in reports:
                print(" ", rep)
            continue

        if user_in == "/rollback":
            if assistant.rollback_last_sleep():
                assistant.save_checkpoint(CKPT_PATH)
                print("[ROLLBACK] Restored pre-Sleep in-memory weights and saved checkpoint.")
            elif os.path.exists(BACKUP_CKPT_PATH):
                assistant.load_checkpoint(BACKUP_CKPT_PATH)
                assistant.save_checkpoint(CKPT_PATH)
                print(f"[ROLLBACK] Restored previous checkpoint from {BACKUP_CKPT_PATH}.")
            else:
                print("[ROLLBACK] No previous Sleep snapshot or backup checkpoint available.")
            continue

        if user_in == "/eval":
            rows = assistant.store.read_all()
            if not rows or assistant.head.num_classes == 0:
                print("[EVAL] No stored interactions or registered intents to evaluate.")
                continue
            texts = [r["text"] for r in rows]
            labels = [r["intent_id"] for r in rows]
            domains = [r["domain"] for r in rows]
            res = assistant.predict_task_free(texts, include_fast_weights=True, check_ood=True)
            acc = float((res["preds"] == np.array(labels, dtype=np.int64)).mean()) * 100.0
            r_acc = (
                sum(1 for r, d in zip(res["routed_domains"], domains) if r == d) / max(len(domains), 1)
            ) * 100.0
            ood_rate = (sum(1 for d in res["ood_decisions"] if d.is_ood) / max(len(texts), 1)) * 100.0
            print(
                f"[EVAL] Samples={len(texts)} | Task-Free Acc={acc:.2f}% | "
                f"Router Acc={r_acc:.2f}% | OOD Flag Rate={ood_rate:.2f}% | "
                f"Latency={res['latency_ms']:.2f} ms | Peak VRAM={assistant.backend.peak_vram_mb():.2f} MB"
            )
            continue

        last_text = user_in
        if assistant.head.num_classes == 0:
            print("No intents registered yet. Use: /new <intent_name> <domain> <example phrase>")
            continue

        out = assistant.predict_task_free([user_in], include_fast_weights=True, check_ood=True)
        pid = int(out["preds"][0])
        conf = float(out["probs"][0, pid])
        dom = out["routed_domains"][0]
        ood = out["ood_decisions"][0]
        meta = assistant.registry.get_meta(pid)

        if ood.is_ood:
            print(
                f"Assistant > [CLARIFY] Uncertain/OOD command ({ood.reason}). "
                f"Closest guess: '{meta['name']}' (domain={dom}, conf={conf:.2%}, energy={ood.energy:.2f}).\n"
                f"            Confirm via '/correct {meta['name']}' or teach a new skill with '/new <intent> <domain> {user_in}'."
            )
        else:
            print(
                f"Assistant > Intent: {meta['name']} | Domain: {dom} | Conf: {conf:.2%} | "
                f"Energy: {ood.energy:.2f} | Latency: {out['latency_ms']:.2f} ms"
            )
            if meta.get("action"):
                print(f"            Action: {meta['action']}")
            print("            (If wrong, type: /correct <intent_name>)")


if __name__ == "__main__":
    main()
