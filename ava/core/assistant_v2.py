"""Complete From-Scratch Task-Free Continual-Learning Personal Assistant (v2)."""
import os
import time
import numpy as np

from .gpu_backend import TensorBackend
from .tokenizer import HashingTextVectorizer
from .data_engine import IntentRegistry, InteractionStore, LocalTextAugmenter
from .orthogonal_lora import (
    OrthogonalLoRALinear,
    DynamicExpandingHead,
    AdamOptimizer,
    relu,
    relu_deriv,
    softmax,
    cross_entropy_loss_and_grad,
)
from .prototype_router import TaskFreePrototypeRouter
from .ewc import OnlineEWCRegularizer
from .fast_weights import DynamicHebbianFastWeights


class ContinualAssistantV2:
    """
    Task-Free, Class-Incremental, Weight-Updating Personal Assistant (v2).
    Zero RAG, zero pre-trained weights, zero PyTorch/TF/Sklearn dependencies.
    Runs on RTX 4090 CUDA via CuPy (or CPU NumPy automatically).
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 192,
        lora_rank: int = 8,
        lambda_ewc: float = 200.0,
        replay_capacity: int = 240,
        lr: float = 0.008,
        prefer_gpu: bool = True,
        use_ewc: bool = True,
        use_orthogonal_lora: bool = True,
        use_replay: bool = True,
        registry_path: str = "data/intent_registry.json",
        interactions_path: str = "data/user_interactions.jsonl",
        seed: int = 42,
    ):
        self.backend = TensorBackend(prefer_gpu=prefer_gpu, dtype=np.float32)
        self.xp = self.backend.xp
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.lora_rank = lora_rank
        self.use_ewc = use_ewc
        self.use_orthogonal_lora = use_orthogonal_lora
        self.use_replay = use_replay
        self.replay_capacity = replay_capacity
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.registry = IntentRegistry(registry_path)
        self.store = InteractionStore(interactions_path)
        self.augmenter = LocalTextAugmenter(seed=seed)
        self.vectorizer = HashingTextVectorizer(dim=input_dim)

        self.enc1 = OrthogonalLoRALinear(
            self.backend, input_dim, hidden_dim, rank=lora_rank, alpha=float(lora_rank), seed=seed
        )
        self.enc2 = OrthogonalLoRALinear(
            self.backend, hidden_dim, hidden_dim, rank=lora_rank, alpha=float(lora_rank), seed=seed + 1
        )
        self.head = DynamicExpandingHead(
            self.backend,
            hidden_dim,
            initial_classes=self.registry.num_classes,
            scale=10.0,
            cosine=use_orthogonal_lora,
            seed=seed + 2,
        )

        self.optimizer = AdamOptimizer(self.backend, lr=lr)
        self.lora_optimizer = AdamOptimizer(self.backend, lr=lr * 2.0)
        self.ewc = OnlineEWCRegularizer(self.backend, lambda_ewc=lambda_ewc if use_ewc else 0.0)
        self.router = TaskFreePrototypeRouter(temperature=0.08, max_exemplars=30)
        self.fast_weights = DynamicHebbianFastWeights(
            self.backend, key_dim=input_dim, num_classes=self.registry.num_classes
        )

        self.replay_buffer = []
        self.total_seen = 0
        self.domain_val_sets = {}

    def named_shared_params(self):
        return [
            ("enc1.W", self.enc1.W),
            ("enc1.b", self.enc1.b),
            ("enc2.W", self.enc2.W),
            ("enc2.b", self.enc2.b),
            ("head.W", self.head.W),
            ("head.b", self.head.b),
        ]

    def named_shared_grads(self):
        return [
            ("enc1.W", self.enc1.dW),
            ("enc1.b", self.enc1.db),
            ("enc2.W", self.enc2.dW),
            ("enc2.b", self.enc2.db),
            ("head.W", self.head.dW),
            ("head.b", self.head.db),
        ]

    def _encode_hidden(self, X, domain_id: str = None, domain_weights: dict = None):
        self._z1 = self.enc1.forward(X, domain_id=domain_id, domain_weights=domain_weights)
        self._a1 = relu(self.xp, self._z1)
        self._z2 = self.enc2.forward(self._a1, domain_id=domain_id, domain_weights=domain_weights)
        self._a2 = relu(self.xp, self._z2)
        return self._a1 + 0.5 * self._a2

    def forward(self, X, domain_id: str = None, domain_weights: dict = None, include_fast_weights: bool = True):
        h = self._encode_hidden(X, domain_id=domain_id, domain_weights=domain_weights)
        logits = self.head.forward(h)
        if include_fast_weights and self.fast_weights.num_classes == self.head.num_classes:
            logits = logits + self.fast_weights.query(X)
        return logits

    def _backward_from_logits(self, d_logits, train_base: bool = True, train_adapter: bool = True):
        d_h = self.head.backward(d_logits)
        d_a2 = 0.5 * d_h
        d_z2 = d_a2 * relu_deriv(self.xp, self._z2)
        d_a1_from_enc2 = self.enc2.backward(d_z2, train_base=train_base, train_adapter=train_adapter)
        d_a1 = d_h + d_a1_from_enc2
        d_z1 = d_a1 * relu_deriv(self.xp, self._z1)
        self.enc1.backward(d_z1, train_base=train_base, train_adapter=train_adapter)

    def forward_and_backward_single(self, x, y, domain_id: str = None):
        dom = domain_id if self.use_orthogonal_lora else None
        logits = self.forward(x, domain_id=dom, include_fast_weights=False)
        loss, d_logits, _ = cross_entropy_loss_and_grad(self.xp, logits, y)
        self._backward_from_logits(d_logits, train_base=True, train_adapter=False)
        return loss

    def register_intent(self, name: str, domain: str, seed_examples=None, action: str = "") -> int:
        intent_id = self.registry.register(name=name, domain=domain, action=action)
        target_classes = self.registry.num_classes

        if target_classes > self.head.num_classes:
            imprinted = None
            if seed_examples:
                X_seed_cpu = self.vectorizer.encode_batch(seed_examples)
                X_seed = self.backend.array(X_seed_cpu)
                h_seed = self._encode_hidden(X_seed, domain_id=None)
                mean_h = self.backend.to_cpu(self.xp.mean(h_seed, axis=0, keepdims=True)).T
                norm = float(np.linalg.norm(mean_h)) + 1e-8
                imprinted = (mean_h / norm).astype(np.float32)
            self.head.expand_to(target_classes, imprinted_cols=imprinted)
            self.fast_weights.expand_to(target_classes)

        if seed_examples:
            for ex in seed_examples:
                self.store.log(ex, intent_id=intent_id, domain=domain, source="seed", consolidated=False)
                vec = self.backend.array(self.vectorizer.encode_one(ex))
                self.fast_weights.update(vec, intent_id)
        return intent_id

    def one_shot_correct(self, text: str, intent_name: str, domain: str = None):
        intent_id = self.registry.get_id_by_name(intent_name)
        if intent_id is None:
            if domain is None:
                domain = "personal"
            return self.register_intent(intent_name, domain=domain, seed_examples=[text])

        meta = self.registry.get_meta(intent_id)
        vec = self.backend.array(self.vectorizer.encode_one(text))
        self.fast_weights.update(vec, intent_id)
        self.store.log(text, intent_id=intent_id, domain=meta["domain"], source="wake_correction", consolidated=False)
        return intent_id

    def _add_to_replay(self, X_cpu: np.ndarray, y_cpu: np.ndarray, domain_id: str):
        if not self.use_replay or self.replay_capacity <= 0:
            return
        for i in range(X_cpu.shape[0]):
            self.total_seen += 1
            item = (X_cpu[i].copy(), int(y_cpu[i]), domain_id)
            if len(self.replay_buffer) < self.replay_capacity:
                self.replay_buffer.append(item)
            else:
                counts = {}
                for _, lbl, _ in self.replay_buffer:
                    counts[lbl] = counts.get(lbl, 0) + 1
                max_cls = max(counts, key=counts.get)
                candidates = [idx for idx, (_, lbl, _) in enumerate(self.replay_buffer) if lbl == max_cls]
                rep_idx = int(self.rng.choice(candidates))
                self.replay_buffer[rep_idx] = item

    def _sample_replay(self, batch_size: int):
        if not self.replay_buffer:
            return None, None
        k = min(batch_size, len(self.replay_buffer))
        idxs = self.rng.choice(len(self.replay_buffer), size=k, replace=False)
        Xr_cpu = np.vstack([self.replay_buffer[i][0] for i in idxs])
        yr_cpu = np.array([self.replay_buffer[i][1] for i in idxs], dtype=np.int64)
        return self.backend.array(Xr_cpu), self.backend.int_array(yr_cpu)

    def _snapshot_weights(self):
        return {
            "enc1_W": self.enc1.W.copy(),
            "enc1_b": self.enc1.b.copy(),
            "enc2_W": self.enc2.W.copy(),
            "enc2_b": self.enc2.b.copy(),
            "head_W": self.head.W.copy(),
            "head_b": self.head.b.copy(),
            "enc1_adapters": {d: {"A": v["A"].copy(), "B": v["B"].copy()} for d, v in self.enc1.adapters.items()},
            "enc2_adapters": {d: {"A": v["A"].copy(), "B": v["B"].copy()} for d, v in self.enc2.adapters.items()},
        }

    def _restore_weights(self, snap):
        self.enc1.W = snap["enc1_W"].copy()
        self.enc1.b = snap["enc1_b"].copy()
        self.enc2.W = snap["enc2_W"].copy()
        self.enc2.b = snap["enc2_b"].copy()
        self.head.W = snap["head_W"].copy()
        self.head.b = snap["head_b"].copy()
        self.enc1.adapters = {d: {"A": v["A"].copy(), "B": v["B"].copy()} for d, v in snap["enc1_adapters"].items()}
        self.enc2.adapters = {d: {"A": v["A"].copy(), "B": v["B"].copy()} for d, v in snap["enc2_adapters"].items()}

    def learn_domain_phase(
        self,
        texts,
        labels,
        domain_id: str,
        epochs: int = 45,
        batch_size: int = 24,
        augment_multiplier: int = 3,
        replay_weight: float = 0.55,
        use_safety_gate: bool = True,
        max_drop_tolerance: float = 0.08,
    ) -> dict:
        t0 = time.perf_counter()
        labels_arr = np.array(labels, dtype=np.int64)
        max_cls = int(np.max(labels_arr)) + 1
        if max_cls > self.head.num_classes:
            self.head.expand_to(max_cls)
            self.fast_weights.expand_to(max_cls)

        n_raw = len(texts)
        perm_raw = self.rng.permutation(n_raw)
        val_n = max(1, int(0.15 * n_raw)) if n_raw >= 12 else 0
        val_idx = perm_raw[:val_n]
        tr_idx = perm_raw[val_n:] if val_n > 0 else perm_raw

        tr_texts = [texts[i] for i in tr_idx]
        tr_labels = [int(labels_arr[i]) for i in tr_idx]
        val_texts = [texts[i] for i in val_idx]
        val_labels = [int(labels_arr[i]) for i in val_idx]

        pre_retentions = {}
        if use_safety_gate and self.domain_val_sets:
            for prev_dom, (vt, vl) in self.domain_val_sets.items():
                if prev_dom != domain_id and len(vt) > 0:
                    pre_retentions[prev_dom] = self.evaluate_task_free(vt, vl)

        if augment_multiplier > 0:
            aug_texts, aug_labels = self.augmenter.augment_dataset(tr_texts, tr_labels, multiplier=augment_multiplier)
        else:
            aug_texts, aug_labels = tr_texts, tr_labels

        X_cpu = self.vectorizer.encode_batch(aug_texts)
        y_cpu = np.array(aug_labels, dtype=np.int64)
        X = self.backend.array(X_cpu)
        y = self.backend.int_array(y_cpu)
        n = X_cpu.shape[0]

        dom = domain_id if self.use_orthogonal_lora else None
        if dom is not None:
            self.enc1.ensure_adapter(dom, seed=self.seed)
            self.enc2.ensure_adapter(dom, seed=self.seed + 1)

        snap = self._snapshot_weights()
        orig_lambda = self.ewc.lambda_ewc
        gate_retried = False

        for attempt in range(2):
            cur_replay_w = replay_weight if attempt == 0 else min(0.70, replay_weight + 0.12)
            if attempt == 1:
                self._restore_weights(snap)
                if self.use_ewc:
                    self.ewc.lambda_ewc = orig_lambda * 2.5
                gate_retried = True

            for _ in range(epochs):
                perm = self.rng.permutation(n)
                for start in range(0, n, batch_size):
                    idx = perm[start : start + batch_size]
                    xb = X[self.backend.int_array(idx)]
                    yb = y[self.backend.int_array(idx)]

                    logits = self.forward(xb, domain_id=dom, include_fast_weights=False)
                    _, d_logits, _ = cross_entropy_loss_and_grad(self.xp, logits, yb)
                    self._backward_from_logits(d_logits, train_base=True, train_adapter=(dom is not None))

                    grads = {name: g.copy() for name, g in self.named_shared_grads()}

                    if self.use_replay and len(self.replay_buffer) > 0:
                        xr, yr = self._sample_replay(max(batch_size, 32))
                        r_logits = self.forward(xr, domain_id=None, include_fast_weights=False)
                        _, d_r_logits, _ = cross_entropy_loss_and_grad(self.xp, r_logits, yr)
                        self._backward_from_logits(d_r_logits, train_base=True, train_adapter=False)
                        for name, rg in self.named_shared_grads():
                            grads[name] = (1.0 - cur_replay_w) * grads[name] + cur_replay_w * rg

                    if self.use_ewc:
                        for name, param in self.named_shared_params():
                            grads[name] = grads[name] + self.ewc.penalty_grad(name, param)

                    self.enc1.W = self.optimizer.step("enc1.W", self.enc1.W, grads["enc1.W"])
                    self.enc1.b = self.optimizer.step("enc1.b", self.enc1.b, grads["enc1.b"])
                    self.enc2.W = self.optimizer.step("enc2.W", self.enc2.W, grads["enc2.W"])
                    self.enc2.b = self.optimizer.step("enc2.b", self.enc2.b, grads["enc2.b"])
                    self.head.W = self.optimizer.step("head.W", self.head.W, grads["head.W"])
                    if not self.head.cosine:
                        self.head.b = self.optimizer.step("head.b", self.head.b, grads["head.b"])

                    if dom is not None:
                        for lname, layer in [("enc1", self.enc1), ("enc2", self.enc2)]:
                            ad = layer.adapters[dom]
                            gd = layer.adapter_grads[dom]
                            ad["A"] = self.lora_optimizer.step(f"{lname}.{dom}.A", ad["A"], gd["dA"])
                            ad["A"] = layer.project_orthogonal(ad["A"])
                            ad["B"] = self.lora_optimizer.step(f"{lname}.{dom}.B", ad["B"], gd["dB"])

            if not pre_retentions:
                break
            max_drop = 0.0
            for prev_dom, old_acc in pre_retentions.items():
                vt, vl = self.domain_val_sets[prev_dom]
                new_acc = self.evaluate_task_free(vt, vl)
                max_drop = max(max_drop, old_acc - new_acc)
            if max_drop <= max_drop_tolerance:
                break

        self.ewc.lambda_ewc = orig_lambda

        X_raw_cpu = self.vectorizer.encode_batch(tr_texts)
        self.router.update_domain(domain_id, X_raw_cpu)

        if dom is not None:
            self.enc1.lock_domain_subspace(dom)
            self.enc2.lock_domain_subspace(dom)

        if self.use_ewc:
            self.ewc.consolidate(self, self.backend.array(X_raw_cpu), self.backend.int_array(tr_labels), domain_id=dom)

        self._add_to_replay(X_raw_cpu, np.array(tr_labels, dtype=np.int64), domain_id)

        if val_n > 0:
            self.domain_val_sets[domain_id] = (val_texts, val_labels)

        self.fast_weights.reset()

        return {
            "domain": domain_id,
            "train_samples": n,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "safety_gate_retried": gate_retried,
            "device": self.backend.device_info()["backend"],
        }

    def predict_task_free(self, texts, include_fast_weights: bool = True):
        if self.head.num_classes == 0:
            return np.array([], dtype=np.int64), np.zeros((len(texts), 0)), []

        X_cpu = self.vectorizer.encode_batch(texts)
        preds, all_probs, routed_domains = [], [], []

        for i in range(X_cpu.shape[0]):
            xi_cpu = X_cpu[i : i + 1]
            best_dom, dom_weights = self.router.route_single(xi_cpu[0]) if self.use_orthogonal_lora else (None, {})
            xi = self.backend.array(xi_cpu)
            logits = self.forward(
                xi,
                domain_id=None,
                domain_weights=dom_weights if dom_weights else None,
                include_fast_weights=include_fast_weights,
            )
            probs = self.backend.to_cpu(softmax(self.xp, logits))[0]
            preds.append(int(np.argmax(probs)))
            all_probs.append(probs)
            routed_domains.append(best_dom)

        return np.array(preds, dtype=np.int64), np.vstack(all_probs), routed_domains

    def evaluate_task_free(self, texts, labels) -> float:
        if not texts:
            return 0.0
        preds, _, _ = self.predict_task_free(texts, include_fast_weights=False)
        return float(np.mean(preds == np.array(labels, dtype=np.int64)))

    def sleep_consolidate_from_store(self, epochs: int = 45) -> list:
        rows = [r for r in self.store.read_all() if not r.get("consolidated", False)]
        if not rows:
            return []
        by_domain = {}
        for r in rows:
            by_domain.setdefault(r["domain"], []).append((r["text"], r["intent_id"]))

        reports = []
        for dom, pairs in by_domain.items():
            texts = [p[0] for p in pairs]
            labels = [p[1] for p in pairs]
            reports.append(self.learn_domain_phase(texts, labels, domain_id=dom, epochs=epochs))

        self.store.mark_all_consolidated()
        return reports

    def save_checkpoint(self, filepath: str):
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        payload = {
            "enc1_W": self.backend.to_cpu(self.enc1.W),
            "enc1_b": self.backend.to_cpu(self.enc1.b),
            "enc2_W": self.backend.to_cpu(self.enc2.W),
            "enc2_b": self.backend.to_cpu(self.enc2.b),
            "head_W": self.backend.to_cpu(self.head.W),
            "head_b": self.backend.to_cpu(self.head.b),
            "fast_M": self.backend.to_cpu(self.fast_weights.M),
        }
        if self.enc1.U_basis is not None:
            payload["enc1_U_basis"] = self.backend.to_cpu(self.enc1.U_basis)
        if self.enc2.U_basis is not None:
            payload["enc2_U_basis"] = self.backend.to_cpu(self.enc2.U_basis)

        for lname, layer in [("enc1", self.enc1), ("enc2", self.enc2)]:
            for dom, ad in layer.adapters.items():
                payload[f"{lname}_lora_{dom}_A"] = self.backend.to_cpu(ad["A"])
                payload[f"{lname}_lora_{dom}_B"] = self.backend.to_cpu(ad["B"])

        payload.update(self.router.export_state())
        np.savez(filepath, **payload)

    def load_checkpoint(self, filepath: str):
        data = np.load(filepath)
        self.enc1.W = self.backend.array(data["enc1_W"])
        self.enc1.b = self.backend.array(data["enc1_b"])
        self.enc2.W = self.backend.array(data["enc2_W"])
        self.enc2.b = self.backend.array(data["enc2_b"])
        self.head.W = self.backend.array(data["head_W"])
        self.head.b = self.backend.array(data["head_b"])
        self.head.num_classes = self.head.W.shape[1]
        self.fast_weights.M = self.backend.array(data["fast_M"])
        self.fast_weights.num_classes = self.fast_weights.M.shape[1]

        if "enc1_U_basis" in data.files:
            self.enc1.U_basis = self.backend.array(data["enc1_U_basis"])
        if "enc2_U_basis" in data.files:
            self.enc2.U_basis = self.backend.array(data["enc2_U_basis"])

        self.enc1.adapters = {}
        self.enc2.adapters = {}
        for key in data.files:
            if key.startswith("enc1_lora_") and key.endswith("_A"):
                dom = key[len("enc1_lora_") : -2]
                self.enc1.adapters[dom] = {
                    "A": self.backend.array(data[key]),
                    "B": self.backend.array(data[f"enc1_lora_{dom}_B"]),
                }
            elif key.startswith("enc2_lora_") and key.endswith("_A"):
                dom = key[len("enc2_lora_") : -2]
                self.enc2.adapters[dom] = {
                    "A": self.backend.array(data[key]),
                    "B": self.backend.array(data[f"enc2_lora_{dom}_B"]),
                }

        self.router.load_state(data)


ContinualAssistant = ContinualAssistantV2
