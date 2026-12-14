"""Rigorous Verification & 5-Phase Class-Incremental Stress-Test Suite for Assistant v3."""
import os
import sys
import json
import time
import tempfile
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ava.core.gpu_backend import TensorBackend
from ava.core.encoder import (
    SequenceTransformerEncoder,
    DynamicExpandingHead,
    cross_entropy_loss_and_grad,
    kl_distill_loss_and_grad,
)
from ava.core.assistant_v3 import ContinualAssistantV3


def test_analytical_gradients_fp64():
    """
    FP64 finite-difference vs analytical gradient check (max_err < 1e-5) for EVERY
    trainable tensor in SequenceTransformerEncoder + DynamicExpandingHead + KL loss.
    """
    backend = TensorBackend(prefer_gpu=False, dtype=np.float64)
    rng = np.random.default_rng(123)

    enc = SequenceTransformerEncoder(
        backend,
        token_dim=6,
        lex_dim=8,
        d_model=8,
        num_heads=2,
        ff_dim=8,
        num_layers=1,
        lora_rank=2,
        lora_alpha=4.0,
        max_len=6,
        seed=7,
    )
    enc.ensure_adapter("d1", seed=11)
    for _, layer in enc.lora_layers():
        layer.adapters["d1"]["B"] = backend.array(rng.normal(0.0, 0.25, layer.adapters["d1"]["B"].shape))

    head = DynamicExpandingHead(backend, in_dim=8, initial_classes=3, scale=6.0, cosine=True, seed=19)

    X_seq = backend.array(rng.normal(0.0, 1.0, (2, 4, 6)))
    mask = backend.array([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    X_lex = backend.array(rng.normal(0.0, 1.0, (2, 8)))
    y = backend.int_array([0, 2])
    teacher = backend.array(rng.normal(0.0, 1.0, (2, 3)))

    def forward_loss():
        h = enc.forward(X_seq, mask, x_lex=X_lex, domain_id="d1")
        logits = head.forward(h)
        ce_loss, d_ce, _ = cross_entropy_loss_and_grad(backend.xp, logits, y, label_smoothing=0.04)
        kd_loss, d_kd = kl_distill_loss_and_grad(backend.xp, logits, teacher, temperature=2.0)
        return 0.7 * ce_loss + 0.3 * kd_loss, 0.7 * d_ce + 0.3 * d_kd

    _, d_logits = forward_loss()
    d_h = head.backward(d_logits)
    enc.backward(d_h, train_base=True, train_adapter=True, project_grad=False)

    checks = [(head.W, head.dW, "head.W")]
    shared_grads = dict(enc.named_shared_grads())
    for name, param in enc.named_shared_params():
        checks.append((param, shared_grads[name], name))
    for lname, layer in enc.lora_layers():
        checks.append((layer.adapters["d1"]["A"], layer.adapter_grads["d1"]["dA"], f"{lname}.d1.A"))
        checks.append((layer.adapters["d1"]["B"], layer.adapter_grads["d1"]["dB"], f"{lname}.d1.B"))

    eps = 1e-6
    worst_err = 0.0
    worst_name = ""
    for param, grad, name in checks:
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
        if err > worst_err:
            worst_err = err
            worst_name = name
        assert err < 1e-5, f"FP64 gradient mismatch in {name}: max_err={err:.3e}"

    print(f"[PASS] test_analytical_gradients_fp64 ({len(checks)} tensors checked, worst={worst_name}: {worst_err:.2e} < 1e-5)")


def test_orthogonal_subspace_all_lora_layers():
    """Verifies ||U_old^T A_new||_F < 1e-10 and ||U_old^T dA_new||_F < 1e-10 across all LoRA layers."""
    backend = TensorBackend(prefer_gpu=False, dtype=np.float64)
    enc = SequenceTransformerEncoder(
        backend, token_dim=16, lex_dim=24, d_model=32, num_heads=4, ff_dim=48, num_layers=2, lora_rank=4, seed=42
    )

    for prev in ["dom_1", "dom_2", "dom_3"]:
        enc.ensure_adapter(prev, seed=10)
        enc.lock_domain_subspace(prev)

    enc.ensure_adapter("dom_4", seed=99)
    rng = np.random.default_rng(5)
    x_seq = backend.array(rng.normal(0.0, 1.0, (2, 5, 16)))
    mask = backend.array(np.ones((2, 5)))
    x_lex = backend.array(rng.normal(0.0, 1.0, (2, 24)))
    h = enc.forward(x_seq, mask, x_lex=x_lex, domain_id="dom_4")
    enc.backward(h, train_base=False, train_adapter=True, project_grad=True)

    max_overlap = 0.0
    max_grad_overlap = 0.0
    for lname, layer in enc.lora_layers():
        U = backend.to_cpu(layer.U_basis)
        A_new = backend.to_cpu(layer.adapters["dom_4"]["A"])
        dA_new = backend.to_cpu(layer.adapter_grads["dom_4"]["dA"])
        overlap = float(np.linalg.norm(U.T @ A_new))
        g_overlap = float(np.linalg.norm(U.T @ dA_new))
        max_overlap = max(max_overlap, overlap)
        max_grad_overlap = max(max_grad_overlap, g_overlap)
        assert overlap < 1e-10, f"A_new orthogonality violated in {lname}: {overlap}"
        assert g_overlap < 1e-10, f"dA_new orthogonality violated in {lname}: {g_overlap}"

    print(
        f"[PASS] test_orthogonal_subspace_all_lora_layers "
        f"(max ||U^T A_new||_F = {max_overlap:.2e}, max ||U^T dA_new||_F = {max_grad_overlap:.2e})"
    )


def test_wake_fold_rollback_and_checkpoint():
    """Verifies Wake one-shot correction, Sleep folding, Safety Gate rollback, and .npz persistence."""
    with tempfile.TemporaryDirectory() as tmp:
        reg_p = os.path.join(tmp, "reg.json")
        log_p = os.path.join(tmp, "log.jsonl")
        ckpt_p = os.path.join(tmp, "ckpt_v3.npz")

        model = ContinualAssistantV3(registry_path=reg_p, interactions_path=log_p, prefer_gpu=True, seed=42)
        id0 = model.register_intent("gpu_telemetry", "dev", seed_examples=["check 4090 vram", "show gpu temps"])
        id1 = model.register_intent("deep_focus", "habits", seed_examples=["activate bunker mode", "mute all pings"])

        slang = "engage stealth hyperfocus protocol omega"
        model.one_shot_correct(slang, "deep_focus")
        out = model.predict_task_free([slang], include_fast_weights=True, check_ood=False)
        assert int(out["preds"][0]) == id1, f"Wake one-shot failed: expected {id1}, got {out['preds'][0]}"

        # Verify Sleep consolidation folds and resets fast weights
        rep = model.learn_domain_phase(
            ["check 4090 vram", "show gpu temps", "monitor cuda memory", "gpu fan speed"],
            [id0, id0, id0, id0],
            domain_id="dev",
            epochs=10,
            augment_multiplier=2,
        )
        assert not model.fast_weights.has_updates
        assert model.pre_sleep_snapshot is not None

        # Verify rollback restores pre-sleep state (including fast weights!)
        assert model.rollback_last_sleep() is True
        assert model.fast_weights.has_updates is True

        # Verify checkpoint save/reload bit-exactness
        model.save_checkpoint(ckpt_p)
        reloaded = ContinualAssistantV3(registry_path=reg_p, interactions_path=log_p, prefer_gpu=True, seed=99)
        reloaded.load_checkpoint(ckpt_p)
        out_before = model.predict_task_free([slang], include_fast_weights=True, check_ood=False)
        out_after = reloaded.predict_task_free([slang], include_fast_weights=True, check_ood=False)
        assert np.array_equal(out_before["preds"], out_after["preds"])
        assert np.allclose(out_before["probs"], out_after["probs"], atol=1e-5)

        print(f"[PASS] test_wake_fold_rollback_and_checkpoint (device={rep['device']})")


def run_5phase_task_free_benchmark():
    """
    5-Phase Sequential Class-Incremental Benchmark (0 -> 16 dynamic user intents, strictly task-free).
    Compares Naive_Baseline vs EWC_Only vs V3_Full_Hybrid.
    """
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "v3_personal_benchmark.json")
    with open(data_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    phases = dataset["phases"]
    ood_queries = dataset["ood_queries"]
    phase_names = list(phases.keys())
    num_phases = len(phase_names)

    configs = {
        "Naive_Baseline": dict(use_ewc=False, use_orthogonal_lora=False, use_replay=False, lambda_ewc=0.0),
        "EWC_Only": dict(use_ewc=True, use_orthogonal_lora=False, use_replay=False, lambda_ewc=45.0),
        "V3_Full_Hybrid": dict(use_ewc=True, use_orthogonal_lora=True, use_replay=True, lambda_ewc=45.0),
    }

    results = {}
    for cfg_name, kwargs in configs.items():
        with tempfile.TemporaryDirectory() as tmp:
            model = ContinualAssistantV3(
                token_dim=512,
                lex_dim=1024,
                d_model=64,
                num_heads=4,
                ff_dim=128,
                num_layers=2,
                lora_rank=8,
                lora_alpha=12.0,
                replay_capacity=320,
                lr=0.006,
                prefer_gpu=True,
                registry_path=os.path.join(tmp, "reg.json"),
                interactions_path=os.path.join(tmp, "log.jsonl"),
                seed=42,
                **kwargs,
            )

            R = np.zeros((num_phases, num_phases), dtype=np.float64)  # R[t, j] accuracy on phase j after phase t
            fwt_scores = []
            latencies_ms = []
            peak_vram = 0.0
            held_out = {}

            for t, dom in enumerate(phase_names):
                tr_texts, tr_labels = [], []
                te_texts, te_labels = [], []

                for intent_name, info in phases[dom].items():
                    exs = info["examples"]
                    iid = model.register_intent(
                        name=intent_name,
                        domain=dom,
                        seed_examples=exs[:2],
                        action=info["action"],
                    )
                    tr_texts.extend(exs[:10])
                    tr_labels.extend([iid] * 10)
                    te_texts.extend(exs[10:])
                    te_labels.extend([iid] * 2)

                held_out[dom] = (te_texts, te_labels)

                # Forward Transfer probe: zero-shot accuracy on phase t using imprinted seeds + prior backbone
                if t > 0:
                    zs_acc = model.evaluate_task_free(te_texts, te_labels)
                    chance = 1.0 / float(max(model.head.num_classes, 1))
                    fwt_scores.append(zs_acc - chance)

                rep = model.learn_domain_phase(
                    tr_texts,
                    tr_labels,
                    domain_id=dom,
                    epochs=28,
                    batch_size=24,
                    augment_multiplier=4,
                    use_safety_gate=kwargs["use_orthogonal_lora"],
                )
                latencies_ms.append(rep["elapsed_ms"])
                peak_vram = max(peak_vram, rep["peak_vram_mb"])

                for j in range(t + 1):
                    vt, vl = held_out[phase_names[j]]
                    R[t, j] = model.evaluate_task_free(vt, vl) * 100.0

            avg_final_acc = float(np.mean(R[-1, :]))
            bwt = float(np.mean([R[-1, j] - R[j, j] for j in range(num_phases - 1)]))
            fwt = float(np.mean(fwt_scores)) * 100.0 if fwt_scores else 0.0

            # Task-Free Router Accuracy & OOD Rejection Rate
            if kwargs["use_orthogonal_lora"]:
                correct_route, total_route = 0, 0
                in_dist_accepted = 0
                for dom, (vt, _) in held_out.items():
                    out = model.predict_task_free(vt, include_fast_weights=False, check_ood=True)
                    correct_route += sum(1 for r in out["routed_domains"] if r == dom)
                    in_dist_accepted += sum(1 for d in out["ood_decisions"] if not d.is_ood)
                    total_route += len(vt)
                router_acc = 100.0 * correct_route / max(total_route, 1)
                in_dist_accept_rate = 100.0 * in_dist_accepted / max(total_route, 1)

                ood_out = model.predict_task_free(ood_queries, include_fast_weights=False, check_ood=True)
                ood_rejected = sum(1 for d in ood_out["ood_decisions"] if d.is_ood)
                ood_rej_rate = 100.0 * ood_rejected / max(len(ood_queries), 1)
            else:
                router_acc = 0.0
                in_dist_accept_rate = 0.0
                ood_rej_rate = 0.0

            final_map = {phase_names[j]: round(float(R[-1, j]), 2) for j in range(num_phases)}
            results[cfg_name] = {
                "final_phase_accuracies": final_map,
                "average_final_accuracy": round(avg_final_acc, 2),
                "backward_transfer_bwt": round(bwt, 2),
                "forward_transfer_fwt": round(fwt, 2),
                "task_free_router_accuracy": round(router_acc, 2),
                "in_dist_accept_rate": round(in_dist_accept_rate, 2),
                "ood_rejection_rate": round(ood_rej_rate, 2),
                "avg_phase_train_ms": round(float(np.mean(latencies_ms)), 2),
                "peak_vram_mb": round(peak_vram, 2),
                "total_intents": model.head.num_classes,
            }
            print(
                f"[BENCHMARK] {cfg_name:16s} | AvgAcc: {avg_final_acc:6.2f}% | BWT: {bwt:+6.2f}% | "
                f"FWT: {fwt:+6.2f}% | Router: {router_acc:6.2f}% | OOD Rej: {ood_rej_rate:6.2f}% | "
                f"InDist Accept: {in_dist_accept_rate:6.2f}% | Latency: {np.mean(latencies_ms):7.1f} ms | "
                f"PeakVRAM: {peak_vram:.2f} MB"
            )
            print(f"            Per-phase: {final_map}")

    v3 = results["V3_Full_Hybrid"]
    assert v3["average_final_accuracy"] >= 85.0, (
        f"Target >85% task-free retention missed: got {v3['average_final_accuracy']}%"
    )
    assert v3["task_free_router_accuracy"] >= 80.0, f"Router acc too low: {v3['task_free_router_accuracy']}%"
    assert v3["ood_rejection_rate"] >= 70.0, f"OOD rejection rate too low: {v3['ood_rejection_rate']}%"
    print("[PASS] run_5phase_task_free_benchmark (v3 > 85% across 5 phases & 16 intents!)")
    return results


if __name__ == "__main__":
    test_analytical_gradients_fp64()
    test_orthogonal_subspace_all_lora_layers()
    test_wake_fold_rollback_and_checkpoint()
    bench = run_5phase_task_free_benchmark()
    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "v3_benchmark_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bench, f, indent=2)
    print(f"Saved v3 benchmark results to {out_path}")
