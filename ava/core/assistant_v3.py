"""Unified Wake-Sleep Continual-Learning Personal Assistant Engine (v3)."""
import os
import time
import numpy as np

from .gpu_backend import TensorBackend
from .data_engine import IntentRegistry, InteractionStore, LocalTextAugmenter
from .encoder import (
    SequenceTokenizer,
    SequenceTransformerEncoder,
    DynamicExpandingHead,
    AdamWOptimizer,
    softmax,
    cross_entropy_loss_and_grad,
    kl_distill_loss_and_grad,
)
from .router import OODPrototypeRouter
from .consolidation import (
    OnlineEWCRegularizer,
    BalancedReplayBuffer,
    DynamicHebbianFastWeights,
    ForgettingSafetyGate,
)


class ContinualAssistantV3:
    """
    Research-Grade, Task-Free, Class-Incremental Continual Personal Assistant (v3).
    100% from-scratch CuPy CUDA + NumPy CPU fallback (zero external ML frameworks).

    Architecture:
      1. Subword + Positional Sequence Tokenizer (zero fixed vocab)
      2. 2-Layer RoPE Transformer Sequence Encoder + Orthogonal Subspace LoRA (O-LoRA)
      3. Bias-Free Cosine-Normalized Dynamic Expanding Head with Weight Imprinting
      4. Dual-Space Task-Free Prototype Router (Regularized Mahalanobis + Energy OOD Gate)
      5. Wake-Mode Dynamic Hebbian Fast Weights + Wake-to-Sleep Knowledge Folding (DER++)
      6. Online EWC + Domain-Matched Balanced Replay + Forgetting Safety Gate w/ Rollback
    """

    def __init__(
        self,
        token_dim: int = 512,
        lex_dim: int = 1024,
        d_model: int = 64,
        num_heads: int = 4,
        ff_dim: int = 128,
        num_layers: int = 2,
        max_len: int = 24,
        lora_rank: int = 8,
        lora_alpha: float = 12.0,
        lambda_ewc: float = 45.0,
        replay_capacity: int = 320,
        lr: float = 0.006,
        weight_decay: float = 2e-4,
        prefer_gpu: bool = True,
        use_ewc: bool = True,
        use_orthogonal_lora: bool = True,
        use_replay: bool = True,
        max_drop_tolerance: float = 0.10,
        registry_path: str = "data/intent_registry.json",
        interactions_path: str = "data/user_interactions.jsonl",
        seed: int = 42,
    ):
        self.backend = TensorBackend(prefer_gpu=prefer_gpu, dtype=np.float32)
        self.xp = self.backend.xp
        self.token_dim = token_dim
        self.lex_dim = lex_dim
        self.d_model = d_model
        self.lora_rank = lora_rank
        self.use_ewc = use_ewc
        self.use_orthogonal_lora = use_orthogonal_lora
        self.use_replay = use_replay
        self.base_lr = lr
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.registry = IntentRegistry(registry_path)
        self.store = InteractionStore(interactions_path)
        self.augmenter = LocalTextAugmenter(seed=seed)
        self.tokenizer = SequenceTokenizer(max_len=max_len, token_dim=token_dim, lex_dim=lex_dim)

        self.encoder = SequenceTransformerEncoder(
            self.backend,
            token_dim=token_dim,
            lex_dim=lex_dim,
            d_model=d_model,
            num_heads=num_heads,
            ff_dim=ff_dim,
            num_layers=num_layers,
            lora_rank=lora_rank if use_orthogonal_lora else 0,
            lora_alpha=lora_alpha,
            max_len=max_len,
            seed=seed,
        )
        self.head = DynamicExpandingHead(
            self.backend,
            in_dim=d_model,
            initial_classes=self.registry.num_classes,
            scale=12.0,
            cosine=True,
            seed=seed + 50,
        )

        self.optimizer = AdamWOptimizer(self.backend, lr=lr, weight_decay=weight_decay)
        self.lora_optimizer = AdamWOptimizer(self.backend, lr=lr * 2.0, weight_decay=0.0)
        self.ewc = OnlineEWCRegularizer(self.backend, lambda_ewc=lambda_ewc if use_ewc else 0.0)
        self.router = OODPrototypeRouter(temperature=0.08, max_exemplars=40, shrinkage=0.65)
        self.replay = BalancedReplayBuffer(max_capacity=replay_capacity, seed=seed)
        self.fast_weights = DynamicHebbianFastWeights(
            self.backend, key_dim=lex_dim, num_classes=self.registry.num_classes
        )
        self.safety_gate = ForgettingSafetyGate(max_drop_tolerance=max_drop_tolerance)

        self.domain_val_sets = {}
        self.pre_sleep_snapshot = None

    def named_shared_params(self):
        return self.encoder.named_shared_params() + [("head.W", self.head.W), ("head.b", self.head.b)]

    def named_shared_grads(self):
        return self.encoder.named_shared_grads() + [("head.W", self.head.dW), ("head.b", self.head.db)]

    def _encode_texts_to_device(self, texts):
        x_seq_cpu, mask_cpu, x_lex_cpu = self.tokenizer.encode_batch(texts)
        return (
            self.backend.array(x_seq_cpu),
            self.backend.array(mask_cpu),
            self.backend.array(x_lex_cpu),
            x_lex_cpu,
        )

    def forward(
        self,
        x_seq,
        mask,
        x_lex=None,
        domain_id: str = None,
        domain_weights: dict = None,
        include_fast_weights: bool = True,
    ):
        h = self.encoder.forward(x_seq, mask, x_lex=x_lex, domain_id=domain_id, domain_weights=domain_weights)
        logits = self.head.forward(h)
        if (
            include_fast_weights
            and x_lex is not None
            and self.fast_weights.has_updates
            and self.fast_weights.num_classes == self.head.num_classes
        ):
            logits = logits + self.fast_weights.query(x_lex)
        return logits, h

    def _backward_from_logits(self, d_logits, train_base: bool = True, train_adapter: bool = True):
        d_h = self.head.backward(d_logits)
        return self.encoder.backward(d_h, train_base=train_base, train_adapter=train_adapter, project_grad=True)

    def forward_and_backward_single(self, x_seq, mask, x_lex, y, domain_id: str = None):
        dom = domain_id if self.use_orthogonal_lora else None
        logits, _ = self.forward(x_seq, mask, x_lex=x_lex, domain_id=dom, include_fast_weights=False)
        loss, d_logits, _ = cross_entropy_loss_and_grad(self.xp, logits, y)
        self._backward_from_logits(d_logits, train_base=True, train_adapter=False)
        return loss

    def register_intent(self, name: str, domain: str, seed_examples=None, action: str = "") -> int:
        intent_id = self.registry.register(name=name, domain=domain, action=action)
        target_classes = self.registry.num_classes

        if target_classes > self.head.num_classes:
            imprinted = None
            if seed_examples:
                x_seq, mask, x_lex, _ = self._encode_texts_to_device(seed_examples)
                h_seed = self.encoder.forward(x_seq, mask, x_lex=x_lex, domain_id=None)
                mean_h = self.backend.to_cpu(self.xp.mean(h_seed, axis=0, keepdims=True)).T
                norm = float(np.linalg.norm(mean_h)) + 1e-8
                imprinted = (mean_h / norm).astype(np.float32)
            self.head.expand_to(target_classes, imprinted_cols=imprinted)
            self.fast_weights.expand_to(target_classes)

        if seed_examples:
            for ex in seed_examples:
                self.store.log(ex, intent_id=intent_id, domain=domain, source="seed", consolidated=False)
                lex_vec = self.backend.array(self.tokenizer.encode_lex_one(ex))
                self.fast_weights.update(lex_vec, intent_id)
        return intent_id

    def one_shot_correct(self, text: str, intent_name: str, domain: str = None) -> int:
        intent_id = self.registry.get_id_by_name(intent_name)
        if intent_id is None:
            return self.register_intent(intent_name, domain=domain or "personal", seed_examples=[text])

        meta = self.registry.get_meta(intent_id)
        lex_vec = self.backend.array(self.tokenizer.encode_lex_one(text))
        self.fast_weights.update(lex_vec, intent_id)
        self.store.log(text, intent_id=intent_id, domain=meta["domain"], source="wake_correction", consolidated=False)
        return intent_id

    def _apply_shared_updates(self, grads: dict, lr_scale: float = 1.0):
        old_lr = self.optimizer.lr
        self.optimizer.lr = old_lr * lr_scale
        for name, param in self.encoder.named_shared_params():
            updated = self.optimizer.step(name, param, grads[name], apply_wd=True)
            self.encoder.set_shared_param(name, updated)
        # Head always uses full lr so new class columns converge fast
        self.optimizer.lr = old_lr
        self.head.W = self.optimizer.step("head.W", self.head.W, grads["head.W"], apply_wd=True)
        if not self.head.cosine:
            self.head.b = self.optimizer.step("head.b", self.head.b, grads["head.b"], apply_wd=False)

    def _refresh_all_router_prototypes(self, calibrate: bool = True):
        """Re-projects stored replay items through current shared encoder to prevent prototype drift."""
        if not self.use_orthogonal_lora:
            return
        grouped = self.replay.all_by_domain()
        all_sem, all_lex, all_logits = [], [], []
        for dom, items in grouped.items():
            texts = [it["text"] for it in items]
            x_seq, mask, x_lex, x_lex_cpu = self._encode_texts_to_device(texts)
            sem_gpu = self.encoder.forward(x_seq, mask, x_lex=x_lex, domain_id=None)
            sem_cpu = self.backend.to_cpu(sem_gpu)
            self.router.update_domain(dom, sem_cpu, x_lex_cpu, replace=True)
            logits_gpu, _ = self.forward(x_seq, mask, x_lex=x_lex, domain_id=dom, include_fast_weights=False)
            all_sem.append(sem_cpu)
            all_lex.append(x_lex_cpu)
            all_logits.append(self.backend.to_cpu(logits_gpu))

        if calibrate and all_sem:
            self.router.calibrate_ood(np.vstack(all_sem), np.vstack(all_lex), np.vstack(all_logits))

    def learn_domain_phase(
        self,
        texts,
        labels,
        domain_id: str,
        epochs: int = 36,
        batch_size: int = 24,
        augment_multiplier: int = 4,
        replay_weight: float = 0.42,
        kd_weight: float = 0.35,
        wake_fold_weight: float = 0.20,
        use_safety_gate: bool = True,
    ) -> dict:
        self.backend.reset_peak_vram()
        labels_arr = np.array(labels, dtype=np.int64)
        max_cls = int(np.max(labels_arr)) + 1
        if max_cls > self.head.num_classes:
            self.head.expand_to(max_cls)
            self.fast_weights.expand_to(max_cls)

        # Stratified validation split (preserve 1 sample per class if >= 4/class)
        n_raw = len(texts)
        val_idx, tr_idx = [], []
        by_cls = {}
        for i, lbl in enumerate(labels_arr):
            by_cls.setdefault(int(lbl), []).append(i)
        for lbl, idxs in by_cls.items():
            perm_c = self.rng.permutation(idxs)
            if len(perm_c) >= 5:
                val_idx.append(int(perm_c[0]))
                tr_idx.extend(int(x) for x in perm_c[1:])
            else:
                tr_idx.extend(int(x) for x in perm_c)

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

        with self.backend.profile(f"sleep_{domain_id}"):
            x_seq, mask, x_lex, _ = self._encode_texts_to_device(aug_texts)
            y = self.backend.int_array(np.array(aug_labels, dtype=np.int64))
            n = len(aug_texts)

            dom = domain_id if self.use_orthogonal_lora else None
            if dom is not None:
                self.encoder.ensure_adapter(dom, seed=self.seed)

            # Capture Wake-mode teacher logits BEFORE consolidation for Wake-to-Sleep folding
            wake_teacher_logits = None
            if self.fast_weights.has_updates:
                slow0, _ = self.forward(x_seq, mask, x_lex=x_lex, domain_id=dom, include_fast_weights=False)
                wake_teacher_logits = slow0 + self.fast_weights.query(x_lex)

            # Save pre-sleep snapshot for Forgetting Safety Gate & /rollback
            snap = self.safety_gate.capture_snapshot(self)
            self.pre_sleep_snapshot = snap
            orig_lambda = self.ewc.lambda_ewc
            gate_retried = False
            rolled_back = False
            max_drop_seen = 0.0

            base_lr_scale = 0.35 if self.ewc.has_prior else 1.0

            # Pre-encode replay buffer grouped by domain once per phase for speed
            cached_replay = {}
            if self.use_replay and len(self.replay) > 0:
                for r_dom, r_items in self.replay.all_by_domain().items():
                    r_texts = [it["text"] for it in r_items]
                    r_labels = [it["label"] for it in r_items]
                    r_seq, r_mask, r_lex, _ = self._encode_texts_to_device(r_texts)
                    r_y = self.backend.int_array(np.array(r_labels, dtype=np.int64))
                    has_lg = all(it["logits"] is not None for it in r_items)
                    r_lg = None
                    min_c = 0
                    if has_lg:
                        min_c = min(it["logits"].shape[0] for it in r_items)
                        if min_c > 0:
                            r_lg = self.backend.array(np.vstack([it["logits"][:min_c] for it in r_items]))
                    cached_replay[r_dom] = (r_seq, r_mask, r_lex, r_y, r_lg, min_c, len(r_items))

            for attempt in range(2):
                cur_replay_w = replay_weight if attempt == 0 else min(0.55, replay_weight + 0.10)
                if attempt == 1:
                    self.safety_gate.restore_snapshot(self, snap)
                    if dom is not None:
                        self.encoder.ensure_adapter(dom, seed=self.seed)
                    if self.use_ewc:
                        self.ewc.lambda_ewc = orig_lambda * 2.0
                    gate_retried = True

                for _ in range(epochs):
                    perm = self.rng.permutation(n)
                    for start in range(0, n, batch_size):
                        idx_np = perm[start : start + batch_size]
                        idx_dev = self.backend.int_array(idx_np)
                        xb_seq = x_seq[idx_dev]
                        xb_mask = mask[idx_dev]
                        xb_lex = x_lex[idx_dev]
                        yb = y[idx_dev]

                        logits, _ = self.forward(
                            xb_seq, xb_mask, x_lex=xb_lex, domain_id=dom, include_fast_weights=False
                        )
                        _, d_logits, _ = cross_entropy_loss_and_grad(
                            self.xp, logits, yb, label_smoothing=0.04
                        )

                        # Wake-to-Sleep Hebbian Knowledge Folding via KL distillation
                        if wake_teacher_logits is not None and wake_fold_weight > 0.0:
                            tb = wake_teacher_logits[idx_dev]
                            _, d_kd = kl_distill_loss_and_grad(self.xp, logits, tb, temperature=2.0)
                            d_logits = (1.0 - wake_fold_weight) * d_logits + wake_fold_weight * d_kd

                        self._backward_from_logits(d_logits, train_base=True, train_adapter=(dom is not None))
                        grads = {name: g.copy() for name, g in self.named_shared_grads()}

                        # Domain-matched Balanced Replay + DER++ logit distillation
                        if cached_replay:
                            total_replay_items = sum(v[6] for v in cached_replay.values())
                            k_rep = min(max(batch_size, 24), total_replay_items)
                            replay_grads = {name: self.backend.zeros(p.shape) for name, p in self.named_shared_params()}
                            total_used = 0
                            group_results = []

                            for r_dom, (r_seq, r_mask, r_lex, r_y, r_lg, min_c, r_cnt) in cached_replay.items():
                                take = max(1, int(round(k_rep * (r_cnt / float(total_replay_items)))))
                                take = min(take, r_cnt)
                                sel_np = self.rng.choice(r_cnt, size=take, replace=False)
                                sel_dev = self.backend.int_array(sel_np)
                                r_use_dom = r_dom if self.use_orthogonal_lora else None
                                r_logits, _ = self.forward(
                                    r_seq[sel_dev],
                                    r_mask[sel_dev],
                                    x_lex=r_lex[sel_dev],
                                    domain_id=r_use_dom,
                                    include_fast_weights=False,
                                )
                                _, d_r, _ = cross_entropy_loss_and_grad(self.xp, r_logits, r_y[sel_dev])

                                # DER++ distillation over old class columns
                                if kd_weight > 0.0 and r_lg is not None and min_c > 0:
                                    _, d_kd_sub = kl_distill_loss_and_grad(
                                        self.xp, r_logits[:, :min_c], r_lg[sel_dev], temperature=2.0
                                    )
                                    d_r[:, :min_c] = (1.0 - kd_weight) * d_r[:, :min_c] + kd_weight * d_kd_sub

                                # Old locked adapters stay frozen (train_adapter=False)
                                self._backward_from_logits(d_r, train_base=True, train_adapter=False)
                                group_results.append((take, {n_g: g.copy() for n_g, g in self.named_shared_grads()}))
                                total_used += take

                            for take, g_dict in group_results:
                                w_g = float(take) / float(max(total_used, 1))
                                for name, rg in g_dict.items():
                                    replay_grads[name] = replay_grads[name] + w_g * rg

                            for name in grads:
                                grads[name] = (1.0 - cur_replay_w) * grads[name] + cur_replay_w * replay_grads[name]

                        # Online EWC quadratic gradient on shared parameters
                        if self.use_ewc:
                            for name, param in self.named_shared_params():
                                grads[name] = grads[name] + self.ewc.penalty_grad(name, param)

                        self._apply_shared_updates(grads, lr_scale=base_lr_scale)

                        # Update current domain's Orthogonal LoRA adapters + strict subspace projection
                        if dom is not None:
                            for lname, layer in self.encoder.lora_layers():
                                ad = layer.adapters[dom]
                                gd = layer.adapter_grads[dom]
                                ad["A"] = self.lora_optimizer.step(f"{lname}.{dom}.A", ad["A"], gd["dA"], apply_wd=False)
                                ad["A"] = layer.project_orthogonal(ad["A"])
                                ad["B"] = self.lora_optimizer.step(f"{lname}.{dom}.B", ad["B"], gd["dB"], apply_wd=False)

                # Refresh all prototypes before evaluating Safety Gate
                if len(self.replay) > 0:
                    self._refresh_all_router_prototypes(calibrate=False)
                x_tr_seq, tr_mask, tr_lex, tr_lex_cpu = self._encode_texts_to_device(tr_texts)
                tr_sem_cpu = self.backend.to_cpu(
                    self.encoder.forward(x_tr_seq, tr_mask, x_lex=tr_lex, domain_id=None)
                )
                self.router.update_domain(domain_id, tr_sem_cpu, tr_lex_cpu, replace=True)

                ok, max_drop_seen, _ = self.safety_gate.check_retention(self, pre_retentions, domain_id)
                if ok or not use_safety_gate:
                    break

            self.ewc.lambda_ewc = orig_lambda

            # Finalize domain lock, EWC Fisher, Replay Buffer + Teacher Logits, Router refresh
            x_tr_seq, tr_mask, tr_lex, tr_lex_cpu = self._encode_texts_to_device(tr_texts)
            tr_y_dev = self.backend.int_array(np.array(tr_labels, dtype=np.int64))

            if dom is not None:
                self.encoder.lock_domain_subspace(dom)

            if self.use_ewc:
                self.ewc.consolidate(self, x_tr_seq, tr_mask, tr_lex, tr_y_dev, domain_id=dom)

            teacher_lg, _ = self.forward(
                x_tr_seq, tr_mask, x_lex=tr_lex, domain_id=dom, include_fast_weights=False
            )
            self.replay.add_batch(tr_texts, tr_labels, domain_id, teacher_logits_cpu=self.backend.to_cpu(teacher_lg))

            tr_sem_cpu = self.backend.to_cpu(
                self.encoder.forward(x_tr_seq, tr_mask, x_lex=tr_lex, domain_id=None)
            )
            self.router.update_domain(domain_id, tr_sem_cpu, tr_lex_cpu, replace=True)
            if len(self.replay) > 0:
                self._refresh_all_router_prototypes(calibrate=True)

            if val_idx:
                self.domain_val_sets[domain_id] = (val_texts, val_labels)

            # Clear Wake fast weights after folding them into Sleep adapters
            self.fast_weights.reset()

        prof = self.backend.profile_history[-1]
        return {
            "domain": domain_id,
            "train_samples": n,
            "elapsed_ms": prof["elapsed_ms"],
            "peak_vram_mb": prof["peak_vram_mb"],
            "safety_gate_retried": gate_retried,
            "max_val_drop": round(max_drop_seen, 4),
            "rolled_back": rolled_back,
            "device": self.backend.device_info()["backend"],
        }

    def rollback_last_sleep(self) -> bool:
        """Restores pre-Sleep weights, EWC state, router, and Wake fast weights."""
        if self.pre_sleep_snapshot is None:
            return False
        self.safety_gate.restore_snapshot(self, self.pre_sleep_snapshot)
        self.pre_sleep_snapshot = None
        return True

    def predict_task_free(self, texts, include_fast_weights: bool = True, check_ood: bool = True):
        if self.head.num_classes == 0 or not texts:
            return {
                "preds": np.array([], dtype=np.int64),
                "probs": np.zeros((len(texts), 0), dtype=np.float32),
                "routed_domains": [],
                "ood_decisions": [],
                "latency_ms": 0.0,
            }

        t0 = time.perf_counter()
        self.backend.sync()
        x_seq, mask, x_lex, x_lex_cpu = self._encode_texts_to_device(texts)
        sem_base_cpu = self.backend.to_cpu(self.encoder.forward(x_seq, mask, x_lex=x_lex, domain_id=None))

        preds, all_probs, routed_domains, ood_decisions = [], [], [], []

        for i in range(len(texts)):
            if self.use_orthogonal_lora and self.router.prototypes:
                best_dom, dom_weights, r_stats = self.router.route_single(sem_base_cpu[i], x_lex_cpu[i])
            else:
                best_dom, dom_weights, r_stats = None, None, {"min_maha": 0.0, "max_cos": 1.0}

            logits_dev, _ = self.forward(
                x_seq[i : i + 1],
                mask[i : i + 1],
                x_lex=x_lex[i : i + 1],
                domain_id=None,
                domain_weights=dom_weights,
                include_fast_weights=include_fast_weights,
            )
            logits_cpu = self.backend.to_cpu(logits_dev)[0]
            probs_cpu = self.backend.to_cpu(softmax(self.xp, logits_dev, axis=1))[0]
            pred_id = int(np.argmax(probs_cpu))

            preds.append(pred_id)
            all_probs.append(probs_cpu)
            routed_domains.append(best_dom)
            if check_ood:
                ood_decisions.append(self.router.check_ood(r_stats, logits_cpu, probs_cpu))

        self.backend.sync()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "preds": np.array(preds, dtype=np.int64),
            "probs": np.vstack(all_probs),
            "routed_domains": routed_domains,
            "ood_decisions": ood_decisions,
            "latency_ms": latency_ms,
        }

    def evaluate_task_free(self, texts, labels) -> float:
        if not texts:
            return 0.0
        out = self.predict_task_free(texts, include_fast_weights=False, check_ood=False)
        return float(np.mean(out["preds"] == np.array(labels, dtype=np.int64)))

    def sleep_consolidate_from_store(self, epochs: int = 36) -> list:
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
            "head_W": self.backend.to_cpu(self.head.W),
            "head_b": self.backend.to_cpu(self.head.b),
            "fast_M": self.backend.to_cpu(self.fast_weights.M),
            "fast_has_updates": np.array([1 if self.fast_weights.has_updates else 0], dtype=np.int64),
        }
        for name, param in self.encoder.named_shared_params():
            payload[f"enc__{name}"] = self.backend.to_cpu(param)

        for lname, layer in self.encoder.lora_layers():
            if layer.U_basis is not None:
                payload[f"u__{lname}"] = self.backend.to_cpu(layer.U_basis)
            for dom, ad in layer.adapters.items():
                payload[f"lora__{lname}__{dom}__A"] = self.backend.to_cpu(ad["A"])
                payload[f"lora__{lname}__{dom}__B"] = self.backend.to_cpu(ad["B"])

        payload.update(self.ewc.export_state())
        payload.update(self.router.export_state())
        np.savez(filepath, **payload)

    def load_checkpoint(self, filepath: str):
        data = np.load(filepath)
        self.head.W = self.backend.array(data["head_W"])
        self.head.b = self.backend.array(data["head_b"])
        self.head.num_classes = self.head.W.shape[1]
        self.head.dW = self.backend.zeros(self.head.W.shape)
        self.head.db = self.backend.zeros(self.head.b.shape)

        self.fast_weights.M = self.backend.array(data["fast_M"])
        self.fast_weights.num_classes = self.fast_weights.M.shape[1]
        if "fast_has_updates" in data.files:
            self.fast_weights.has_updates = bool(int(data["fast_has_updates"][0]))

        for key in data.files:
            if key.startswith("enc__"):
                name = key[len("enc__") :]
                self.encoder.set_shared_param(name, self.backend.array(data[key]))

        lora_map = dict(self.encoder.lora_layers())
        for layer in lora_map.values():
            layer.adapters = {}
            layer.adapter_grads = {}
            layer.U_basis = None

        for key in data.files:
            if key.startswith("u__"):
                lname = key[len("u__") :]
                if lname in lora_map:
                    lora_map[lname].U_basis = self.backend.array(data[key])
            elif key.startswith("lora__") and key.endswith("__A"):
                parts = key.split("__")
                lname, dom = parts[1], parts[2]
                if lname in lora_map:
                    layer = lora_map[lname]
                    layer.adapters[dom] = {
                        "A": self.backend.array(data[key]),
                        "B": self.backend.array(data[f"lora__{lname}__{dom}__B"]),
                    }
                    layer.adapter_grads[dom] = {
                        "dA": self.backend.zeros((layer.in_dim, layer.rank)),
                        "dB": self.backend.zeros((layer.rank, layer.out_dim)),
                    }

        self.ewc.load_state(data)
        self.router.load_state(data)
