"""Comprehensive test & Task-Free Continual Learning Benchmark for Assistant v2."""
import os
import sys
import json
import tempfile
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ava.core.gpu_backend import TensorBackend
from ava.core.orthogonal_lora import OrthogonalLoRALinear, DynamicExpandingHead, cross_entropy_loss_and_grad
from ava.core.assistant_v2 import ContinualAssistantV2


def test_analytical_gradients():
    """Numerical vs analytical gradient check on OrthogonalLoRALinear + DynamicExpandingHead."""
    backend = TensorBackend(prefer_gpu=False, dtype=np.float64)
    rng = np.random.default_rng(7)
    layer = OrthogonalLoRALinear(backend, in_dim=6, out_dim=5, rank=2, alpha=2.0, seed=1)
    layer.ensure_adapter("d1", seed=2)
    layer.adapters["d1"]["B"] = backend.array(rng.normal(0.0, 0.2, (2, 5)))
    head = DynamicExpandingHead(backend, in_dim=5, initial_classes=3, seed=3)

    X = backend.array(rng.normal(0.0, 1.0, (4, 6)))
    y = backend.int_array([0, 1, 2, 1])

    def forward_loss():
        h = layer.forward(X, domain_id="d1")
        logits = head.forward(h)
        loss, d_logits, _ = cross_entropy_loss_and_grad(backend.xp, logits, y)
        return loss, d_logits

    _, d_logits = forward_loss()
    d_h = head.backward(d_logits)
    layer.backward(d_h, train_base=True, train_adapter=True)

    eps = 1e-6
    for param, grad, name in [
        (head.W, head.dW, "head.W"),
        (layer.W, layer.dW, "layer.W"),
        (layer.b, layer.db, "layer.b"),
        (layer.adapters["d1"]["A"], layer.adapter_grads["d1"]["dA"], "lora.A"),
        (layer.adapters["d1"]["B"], layer.adapter_grads["d1"]["dB"], "lora.B"),
    ]:
        num_grad = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = param[idx]
            param[idx] = orig + eps
            lp, _ = forward_loss()
            param[idx] = orig - eps
            lm, _ = forward_loss()
            param[idx] = orig
            num_grad[idx] = (lp - lm) / (2.0 * eps)
            it.iternext()
        err = float(np.max(np.abs(num_grad - grad)))
        assert err < 1e-5, f"Gradient mismatch in {name}: {err}"
    print("[PASS] test_analytical_gradients (max_err < 1e-5)")


def test_orthogonal_subspace_projection():
    """Verifies new domain LoRA A_new is strictly orthogonal to locked U_basis."""
    backend = TensorBackend(prefer_gpu=False, dtype=np.float64)
    layer = OrthogonalLoRALinear(backend, in_dim=32, out_dim=16, rank=4, alpha=4.0, seed=10)
    layer.ensure_adapter("domain_1", seed=11)
    layer.lock_domain_subspace("domain_1")

    layer.ensure_adapter("domain_2", seed=12)
    A2 = backend.to_cpu(layer.adapters["domain_2"]["A"])
    U = backend.to_cpu(layer.U_basis)
    overlap = float(np.linalg.norm(U.T @ A2))
    assert overlap < 1e-10, f"Orthogonality violated: ||U^T A2|| = {overlap}"
    print(f"[PASS] test_orthogonal_subspace_projection (||U^T A_new||_F = {overlap:.2e})")


def test_wake_one_shot_and_checkpoint():
    """Verifies dynamic intent registration, Wake one-shot slang, and .npz persistence."""
    with tempfile.TemporaryDirectory() as tmp:
        reg_p = os.path.join(tmp, "reg.json")
        log_p = os.path.join(tmp, "log.jsonl")
        ckpt_p = os.path.join(tmp, "ckpt.npz")

        model = ContinualAssistantV2(registry_path=reg_p, interactions_path=log_p, prefer_gpu=True, seed=42)
        id0 = model.register_intent("gpu_check", "dev", seed_examples=["check 4090 temps", "show gpu vram"])
        id1 = model.register_intent("stealth_focus", "habits", seed_examples=["activate bunker mode", "mute all pings"])
        assert model.head.num_classes == 2

        slang = "engage hyperdrive silence protocol ninety"
        model.one_shot_correct(slang, "stealth_focus")
        preds, probs, _ = model.predict_task_free([slang])
        assert int(preds[0]) == id1, f"Wake one-shot failed: expected {id1}, got {preds[0]}"

        model.save_checkpoint(ckpt_p)
        reloaded = ContinualAssistantV2(registry_path=reg_p, interactions_path=log_p, prefer_gpu=True, seed=99)
        reloaded.load_checkpoint(ckpt_p)
        preds2, probs2, _ = reloaded.predict_task_free([slang])
        assert np.array_equal(preds, preds2)
        assert np.allclose(probs, probs2, atol=1e-6)
        print(f"[PASS] test_wake_one_shot_and_checkpoint (one-shot conf={probs[0, id1]:.3f}, reload exact)")


def run_task_free_continual_benchmark():
    """
    Class-Incremental, Task-Free Continual Learning Benchmark across 4 user-defined domains.
    Starts from 0 classes and dynamically expands 3 intents per phase (0 -> 3 -> 6 -> 9 -> 12).
    NO domain_id is passed at test time!
    """
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "starter_personal_dataset.json")
    with open(data_path, "r") as f:
        starter = json.load(f)

    phase_names = list(starter.keys())

    configs = {
        "Naive_TaskFree_Baseline": dict(use_ewc=False, use_orthogonal_lora=False, use_replay=False, lambda_ewc=0.0),
        "V2_Orthogonal_LoRA_Hybrid": dict(use_ewc=True, use_orthogonal_lora=True, use_replay=True, lambda_ewc=35.0),
    }

    results = {}
    for cfg_name, kwargs in configs.items():
        with tempfile.TemporaryDirectory() as tmp:
            model = ContinualAssistantV2(
                input_dim=1024,
                hidden_dim=192,
                lora_rank=8,
                replay_capacity=240,
                lr=0.012,
                prefer_gpu=True,
                registry_path=os.path.join(tmp, "reg.json"),
                interactions_path=os.path.join(tmp, "log.jsonl"),
                seed=42,
                **kwargs,
            )

            held_out = {}
            step_history = []
            router_accs = []

            for step_idx, dom in enumerate(phase_names):
                tr_texts, tr_labels = [], []
                te_texts, te_labels = [], []

                for intent_name, info in starter[dom].items():
                    exs = info["examples"]
                    # Dynamically register each new user-defined intent with first 2 seeds
                    iid = model.register_intent(
                        name=intent_name,
                        domain=dom,
                        seed_examples=exs[:2],
                        action=info["action"],
                    )
                    # First 8 examples -> train, last 2 examples -> strictly unseen held-out test
                    tr_texts.extend(exs[:8])
                    tr_labels.extend([iid] * 8)
                    te_texts.extend(exs[8:])
                    te_labels.extend([iid] * 2)

                held_out[dom] = (te_texts, te_labels)
                model.learn_domain_phase(
                    tr_texts,
                    tr_labels,
                    domain_id=dom,
                    epochs=55,
                    batch_size=24,
                    augment_multiplier=4,
                    use_safety_gate=kwargs["use_orthogonal_lora"],
                )

                # Evaluate strictly TASK-FREE on all domains seen so far
                row = {}
                for eval_dom in phase_names[: step_idx + 1]:
                    vt, vl = held_out[eval_dom]
                    row[eval_dom] = round(model.evaluate_task_free(vt, vl) * 100.0, 2)
                step_history.append(row)

            # Final task-free router accuracy check across all domains
            if kwargs["use_orthogonal_lora"]:
                correct_route = 0
                total_route = 0
                for dom, (vt, _) in held_out.items():
                    _, _, routed = model.predict_task_free(vt, include_fast_weights=False)
                    correct_route += sum(1 for r in routed if r == dom)
                    total_route += len(vt)
                router_acc = round(100.0 * correct_route / max(total_route, 1), 2)
            else:
                router_acc = 0.0

            final_accs = step_history[-1]
            avg_final = round(float(np.mean(list(final_accs.values()))), 2)
            p1_ret = final_accs["phase1_dev"]
            results[cfg_name] = {
                "step_history": step_history,
                "final_phase_accuracies": final_accs,
                "average_final_accuracy": avg_final,
                "phase1_final_retention": p1_ret,
                "task_free_router_accuracy": router_acc,
            }
            print(
                f"[BENCHMARK] {cfg_name:26s} | Avg Final: {avg_final:6.2f}% | "
                f"P1 Retention: {p1_ret:6.2f}% | Router Acc: {router_acc:6.2f}% | All: {final_accs}"
            )

    assert (
        results["V2_Orthogonal_LoRA_Hybrid"]["average_final_accuracy"]
        > results["Naive_TaskFree_Baseline"]["average_final_accuracy"] + 40.0
    ), "V2 Hybrid must massively outperform Naive baseline in Task-Free Continual Learning!"
    print("[PASS] run_task_free_continual_benchmark")
    return results


if __name__ == "__main__":
    test_analytical_gradients()
    test_orthogonal_subspace_projection()
    test_wake_one_shot_and_checkpoint()
    bench = run_task_free_continual_benchmark()
    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "v2_benchmark_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(bench, f, indent=2)
    print(f"Saved v2 benchmark results to {out_path}")