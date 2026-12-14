"""Unit tests and continual-learning benchmark for ContinualPersonalAssistant."""
import os
import sys
import json
import tempfile
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ava.core.layers import LoRALinear, cross_entropy_loss_and_grad
from ava.core.assistant import ContinualPersonalAssistant
from ava.core.data_generator import PHASES, generate_phase_data


def test_lora_linear_gradients():
    """Numerical vs analytical gradient check for LoRALinear (base + adapter)."""
    rng = np.random.default_rng(123)
    layer = LoRALinear(in_dim=8, out_dim=4, rank=3, alpha=3.0, seed=7)
    layer.ensure_adapter("dom_a", seed=11)
    layer.adapters["dom_a"]["B"] = rng.normal(0.0, 0.1, layer.adapters["dom_a"]["B"].shape)

    X = rng.normal(0.0, 1.0, (5, 8))
    y = np.array([0, 1, 2, 3, 1], dtype=np.int64)

    logits = layer.forward(X, domain_id="dom_a")
    _, d_logits, _ = cross_entropy_loss_and_grad(logits, y)
    layer.backward(d_logits, train_base=True, train_adapter=True)

    eps = 1e-6
    for param, grad, name in [
        (layer.W, layer.dW, "W"),
        (layer.b, layer.db, "b"),
        (layer.adapters["dom_a"]["A"], layer.adapter_grads["dom_a"]["dA"], "A"),
        (layer.adapters["dom_a"]["B"], layer.adapter_grads["dom_a"]["dB"], "B"),
    ]:
        num_grad = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = param[idx]
            param[idx] = orig + eps
            l_plus, _, _ = cross_entropy_loss_and_grad(layer.forward(X, domain_id="dom_a"), y)
            param[idx] = orig - eps
            l_minus, _, _ = cross_entropy_loss_and_grad(layer.forward(X, domain_id="dom_a"), y)
            param[idx] = orig
            num_grad[idx] = (l_plus - l_minus) / (2.0 * eps)
            it.iternext()
        max_err = np.max(np.abs(num_grad - grad))
        assert max_err < 1e-6, f"Gradient check failed for {name}: max_err={max_err}"
    print("[PASS] test_lora_linear_gradients (max_err < 1e-6)")


def test_fast_weights_one_shot():
    """Verifies instant one-shot user slang adaptation without backpropagation."""
    assistant = ContinualPersonalAssistant(seed=42)
    slang_cmd = "activate stealth bunker protocol omega"
    target_intent = 9  # focus_mode
    assistant.one_shot_correct(slang_cmd, target_intent)
    preds, probs = assistant.predict([slang_cmd])
    assert int(preds[0]) == target_intent, f"Expected {target_intent}, got {preds[0]}"
    print(f"[PASS] test_fast_weights_one_shot (pred={preds[0]}, conf={probs[0, target_intent]:.3f})")


def test_weight_persistence():
    """Verifies saving and loading local .npz weights produces identical predictions."""
    assistant = ContinualPersonalAssistant(seed=42)
    tr_x, tr_y, te_x, _ = generate_phase_data("phase1_dev", seed=42)
    assistant.learn_phase(tr_x, tr_y, domain_id="phase1_dev", epochs=20)
    assistant.one_shot_correct("custom local trigger phrase", 2)
    preds_before, probs_before = assistant.predict(te_x, domain_id="phase1_dev")

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "weights.npz")
        assistant.save_weights(path)
        reloaded = ContinualPersonalAssistant(seed=999)
        reloaded.load_weights(path)
        preds_after, probs_after = reloaded.predict(te_x, domain_id="phase1_dev")

    assert np.array_equal(preds_before, preds_after), "Predictions diverged after reload"
    assert np.allclose(probs_before, probs_after, atol=1e-12), "Probabilities diverged after reload"
    print("[PASS] test_weight_persistence (exact match after .npz save/load)")


def run_continual_benchmark():
    """
    Compares 3 configurations across 4 sequential life/workflow phases:
      1. Naive Baseline (no EWC, no LoRA, no Replay) -> severe catastrophic forgetting
      2. EWC Only (Fisher penalty, no LoRA, no Replay) -> partial retention
      3. Full Hybrid (EWC + Modular LoRA + Reservoir Replay) -> strong retention + plasticity
    """
    phase_names = list(PHASES.keys())
    datasets = {p: generate_phase_data(p, seed=42) for p in phase_names}

    configs = {
        "Naive_Baseline": dict(use_ewc=False, use_lora=False, use_replay=False, lambda_ewc=0.0),
        "EWC_Only": dict(use_ewc=True, use_lora=False, use_replay=False, lambda_ewc=50.0),
        "Hybrid_EWC_LoRA_Replay": dict(use_ewc=True, use_lora=True, use_replay=True, lambda_ewc=40.0),
    }

    results = {}
    for cfg_name, kwargs in configs.items():
        model = ContinualPersonalAssistant(seed=42, lr=0.015, **kwargs)
        acc_matrix = []

        for step_idx, p_name in enumerate(phase_names):
            tr_x, tr_y, _, _ = datasets[p_name]
            model.learn_phase(tr_x, tr_y, domain_id=p_name, epochs=60, batch_size=16)

            # Evaluate on all phases seen so far
            row = {}
            for eval_p in phase_names[: step_idx + 1]:
                _, _, te_x, te_y = datasets[eval_p]
                row[eval_p] = round(model.evaluate(te_x, te_y, domain_id=eval_p) * 100.0, 2)
            acc_matrix.append(row)

        final_accs = acc_matrix[-1]
        avg_final = round(float(np.mean(list(final_accs.values()))), 2)
        phase1_retention = final_accs["phase1_dev"]
        results[cfg_name] = {
            "step_history": acc_matrix,
            "final_phase_accuracies": final_accs,
            "average_final_accuracy": avg_final,
            "phase1_final_retention": phase1_retention,
        }
        print(
            f"[BENCHMARK] {cfg_name:24s} | Avg Final Acc: {avg_final:6.2f}% | "
            f"Phase 1 Retention: {phase1_retention:6.2f}% | All: {final_accs}"
        )

    assert results["Hybrid_EWC_LoRA_Replay"]["average_final_accuracy"] > results["Naive_Baseline"]["average_final_accuracy"] + 25.0, (
        "Hybrid model did not significantly outperform Naive baseline!"
    )
    print("[PASS] run_continual_benchmark (Hybrid dramatically prevents catastrophic forgetting)")
    return results


if __name__ == "__main__":
    test_lora_linear_gradients()
    test_fast_weights_one_shot()
    test_weight_persistence()
    bench = run_continual_benchmark()
    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "benchmark_results.json")
    with open(out_path, "w") as f:
        json.dump(bench, f, indent=2)
    print(f"Saved benchmark results to {out_path}")
