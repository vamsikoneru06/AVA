"""Online EWC, Balanced Domain-Matched DER++ Replay, Wake Hebbian Fast Weights, and Safety Gate."""
import numpy as np
from .encoder import cross_entropy_loss_and_grad


class OnlineEWCRegularizer:
    """
    Computes empirical diagonal Fisher Information Matrix over shared parameters:
        F_i = (1 / N) * sum_n (dL_n / dtheta_i)^2
        F_total = gamma * F_prev + F_new
    Applies quadratic penalty:
        L_ewc = (lambda_ewc / 2) * sum_i F_i * (theta_i - theta*_i)^2
    Automatically pads Fisher & anchor tensors when the dynamic head expands.
    """

    def __init__(self, backend, lambda_ewc: float = 80.0, gamma: float = 0.85):
        self.backend = backend
        self.xp = backend.xp
        self.lambda_ewc = lambda_ewc
        self.gamma = gamma
        self.fisher = {}
        self.anchor = {}
        self.has_prior = False

    def _pad_to(self, arr, target_shape):
        if arr.shape == target_shape:
            return arr
        out = self.backend.zeros(target_shape)
        if arr.ndim == 1:
            n = min(arr.shape[0], target_shape[0])
            out[:n] = arr[:n]
        else:
            r = min(arr.shape[0], target_shape[0])
            c = min(arr.shape[1], target_shape[1])
            out[:r, :c] = arr[:r, :c]
        return out

    def consolidate(self, model, X_seq, mask, x_lex, y, domain_id: str = None):
        n = X_seq.shape[0]
        if n == 0:
            return
        new_fisher = {name: self.backend.zeros(param.shape) for name, param in model.named_shared_params()}

        for i in range(n):
            xi = X_seq[i : i + 1]
            mi = mask[i : i + 1]
            li = x_lex[i : i + 1]
            yi = y[i : i + 1]
            model.forward_and_backward_single(xi, mi, li, yi, domain_id=domain_id)
            for name, grad in model.named_shared_grads():
                new_fisher[name] = new_fisher[name] + grad * grad

        for name in new_fisher:
            new_fisher[name] = new_fisher[name] / float(n)

        if not self.has_prior:
            self.fisher = new_fisher
        else:
            for name, nf in new_fisher.items():
                if name in self.fisher:
                    old_f = self._pad_to(self.fisher[name], nf.shape)
                    self.fisher[name] = self.gamma * old_f + nf
                else:
                    self.fisher[name] = nf

        self.anchor = {name: param.copy() for name, param in model.named_shared_params()}
        self.has_prior = True

    def penalty_loss(self, named_params) -> float:
        if not self.has_prior or self.lambda_ewc <= 0.0:
            return 0.0
        loss = 0.0
        for name, param in named_params:
            if name not in self.fisher:
                continue
            f = self._pad_to(self.fisher[name], param.shape)
            a = self._pad_to(self.anchor[name], param.shape)
            diff = param - a
            loss += float(self.xp.sum(f * (diff * diff)))
        return 0.5 * self.lambda_ewc * loss

    def penalty_grad(self, name: str, param):
        if not self.has_prior or self.lambda_ewc <= 0.0 or name not in self.fisher:
            return self.backend.zeros(param.shape)
        f = self._pad_to(self.fisher[name], param.shape)
        a = self._pad_to(self.anchor[name], param.shape)
        return self.lambda_ewc * f * (param - a)

    def snapshot(self):
        return {
            "has_prior": self.has_prior,
            "lambda_ewc": self.lambda_ewc,
            "fisher": {k: v.copy() for k, v in self.fisher.items()},
            "anchor": {k: v.copy() for k, v in self.anchor.items()},
        }

    def restore(self, snap):
        self.has_prior = snap["has_prior"]
        self.lambda_ewc = snap["lambda_ewc"]
        self.fisher = {k: v.copy() for k, v in snap["fisher"].items()}
        self.anchor = {k: v.copy() for k, v in snap["anchor"].items()}

    def export_state(self) -> dict:
        out = {"ewc_has_prior": np.array([1 if self.has_prior else 0], dtype=np.int64)}
        for k, v in self.fisher.items():
            out[f"ewc_f__{k}"] = self.backend.to_cpu(v)
        for k, v in self.anchor.items():
            out[f"ewc_a__{k}"] = self.backend.to_cpu(v)
        return out

    def load_state(self, npz_data):
        if "ewc_has_prior" not in npz_data.files:
            return
        self.has_prior = bool(int(npz_data["ewc_has_prior"][0]))
        self.fisher = {}
        self.anchor = {}
        for key in npz_data.files:
            if key.startswith("ewc_f__"):
                name = key[len("ewc_f__") :]
                self.fisher[name] = self.backend.array(npz_data[key])
            elif key.startswith("ewc_a__"):
                name = key[len("ewc_a__") :]
                self.anchor[name] = self.backend.array(npz_data[key])


class BalancedReplayBuffer:
    """
    Balanced per-class episodic buffer storing raw text, label, domain_id,
    and teacher logits (for DER++ dark experience replay distillation).
    """

    def __init__(self, max_capacity: int = 320, seed: int = 42):
        self.max_capacity = max_capacity
        self.rng = np.random.default_rng(seed)
        self.items = []  # list of dicts: {"text": str, "label": int, "domain": str, "logits": np.ndarray}

    def __len__(self):
        return len(self.items)

    def add_batch(self, texts, labels, domain_id: str, teacher_logits_cpu: np.ndarray = None):
        if self.max_capacity <= 0:
            return
        for i, (txt, lbl) in enumerate(zip(texts, labels)):
            lg = teacher_logits_cpu[i].astype(np.float32).copy() if teacher_logits_cpu is not None else None
            entry = {"text": txt, "label": int(lbl), "domain": domain_id, "logits": lg}
            if len(self.items) < self.max_capacity:
                self.items.append(entry)
            else:
                counts = {}
                for it in self.items:
                    counts[it["label"]] = counts.get(it["label"], 0) + 1
                max_cls = max(counts, key=counts.get)
                candidates = [idx for idx, it in enumerate(self.items) if it["label"] == max_cls]
                rep_idx = int(self.rng.choice(candidates))
                self.items[rep_idx] = entry

    def sample_grouped_by_domain(self, batch_size: int):
        """
        Samples balanced replay items across classes and groups them by domain_id
        so each replay group executes through its exact domain adapter.
        """
        if not self.items:
            return {}
        # Stratified class-balanced sampling
        by_cls = {}
        for idx, it in enumerate(self.items):
            by_cls.setdefault(it["label"], []).append(idx)

        classes = list(by_cls.keys())
        k = min(batch_size, len(self.items))
        chosen = []
        per_cls = max(1, k // len(classes))
        for c in classes:
            pool = by_cls[c]
            take = min(per_cls, len(pool))
            sel = self.rng.choice(pool, size=take, replace=False)
            chosen.extend(int(s) for s in sel)

        if len(chosen) < k:
            remaining = [i for i in range(len(self.items)) if i not in set(chosen)]
            extra = min(k - len(chosen), len(remaining))
            if extra > 0:
                chosen.extend(int(s) for s in self.rng.choice(remaining, size=extra, replace=False))
        elif len(chosen) > k:
            chosen = list(self.rng.choice(chosen, size=k, replace=False))

        grouped = {}
        for idx in chosen:
            it = self.items[int(idx)]
            grouped.setdefault(it["domain"], []).append(it)
        return grouped

    def all_by_domain(self):
        grouped = {}
        for it in self.items:
            grouped.setdefault(it["domain"], []).append(it)
        return grouped


class DynamicHebbianFastWeights:
    """
    Wake-mode instant one-shot associative memory:
        M_t = decay * M_{t-1} + eta * outer(k_hat_t, e_{y_t})
    Supports Wake-to-Sleep distillation targets for folding slang corrections
    into long-term Orthogonal LoRA adapters before resetting M.
    """

    def __init__(self, backend, key_dim: int, num_classes: int = 0, decay: float = 0.985, eta: float = 3.5):
        self.backend = backend
        self.xp = backend.xp
        self.key_dim = key_dim
        self.num_classes = num_classes
        self.decay = decay
        self.eta = eta
        self.M = backend.zeros((key_dim, num_classes))
        self.has_updates = False

    def expand_to(self, target_classes: int):
        if target_classes <= self.num_classes:
            return
        added = target_classes - self.num_classes
        extra = self.backend.zeros((self.key_dim, added))
        if self.num_classes == 0:
            self.M = extra
        else:
            self.M = self.xp.concatenate([self.M, extra], axis=1)
        self.num_classes = target_classes

    def update(self, key_vec, target_class: int):
        if target_class >= self.num_classes:
            self.expand_to(target_class + 1)
        k = key_vec.reshape(-1)
        norm = float(self.xp.linalg.norm(k))
        if norm > 1e-8:
            k = k / norm
        v = self.backend.zeros((self.num_classes,))
        v[target_class] = 1.0
        self.M = self.decay * self.M + self.eta * self.xp.outer(k, v)
        self.has_updates = True

    def query(self, keys):
        if self.num_classes == 0 or not self.has_updates:
            return self.backend.zeros((keys.shape[0], self.num_classes))
        norms = self.xp.linalg.norm(keys, axis=1, keepdims=True) + 1e-8
        k_norm = keys / norms
        return k_norm @ self.M

    def snapshot(self):
        return {"M": self.M.copy(), "num_classes": self.num_classes, "has_updates": self.has_updates}

    def restore(self, snap):
        self.M = snap["M"].copy()
        self.num_classes = snap["num_classes"]
        self.has_updates = snap["has_updates"]

    def reset(self):
        self.M = self.backend.zeros((self.key_dim, self.num_classes))
        self.has_updates = False


class ForgettingSafetyGate:
    """
    Snapshots complete model state before Sleep consolidation, evaluates prior-domain
    validation retention, automatically retries with stricter EWC/replay if forgetting
    exceeds tolerance, and exposes full rollback if retention still violates safety bounds.
    """

    def __init__(self, max_drop_tolerance: float = 0.06):
        self.max_drop_tolerance = max_drop_tolerance
        self.last_safe_snapshot = None

    @staticmethod
    def capture_snapshot(assistant) -> dict:
        snap = {
            "shared": {k: v.copy() for k, v in assistant.encoder.named_shared_params()},
            "head_W": assistant.head.W.copy(),
            "head_b": assistant.head.b.copy(),
            "head_num_classes": assistant.head.num_classes,
            "adapters": {},
            "u_bases": {},
            "ewc": assistant.ewc.snapshot(),
            "fast": assistant.fast_weights.snapshot(),
            "router": assistant.router.export_state(),
        }
        for lname, layer in assistant.encoder.lora_layers():
            snap["adapters"][lname] = {
                d: {"A": v["A"].copy(), "B": v["B"].copy()} for d, v in layer.adapters.items()
            }
            snap["u_bases"][lname] = layer.U_basis.copy() if layer.U_basis is not None else None
        return snap

    @staticmethod
    def restore_snapshot(assistant, snap: dict):
        for name, val in snap["shared"].items():
            assistant.encoder.set_shared_param(name, val.copy())
        assistant.head.W = snap["head_W"].copy()
        assistant.head.b = snap["head_b"].copy()
        assistant.head.num_classes = snap["head_num_classes"]
        assistant.head.dW = assistant.backend.zeros(assistant.head.W.shape)
        assistant.head.db = assistant.backend.zeros(assistant.head.b.shape)

        for lname, layer in assistant.encoder.lora_layers():
            layer.adapters = {
                d: {"A": v["A"].copy(), "B": v["B"].copy()} for d, v in snap["adapters"][lname].items()
            }
            for d in layer.adapters:
                layer.adapter_grads[d] = {
                    "dA": assistant.backend.zeros((layer.in_dim, layer.rank)),
                    "dB": assistant.backend.zeros((layer.rank, layer.out_dim)),
                }
            u = snap["u_bases"][lname]
            layer.U_basis = u.copy() if u is not None else None

        assistant.ewc.restore(snap["ewc"])
        assistant.fast_weights.restore(snap["fast"])

        class _NpzWrap:
            def __init__(self, d):
                self._d = d
                self.files = list(d.keys())
            def __getitem__(self, k):
                return self._d[k]

        assistant.router.load_state(_NpzWrap(snap["router"]))

    def check_retention(self, assistant, pre_retentions: dict, current_domain: str):
        if not pre_retentions:
            return True, 0.0, {}
        max_drop = 0.0
        drops = {}
        for prev_dom, old_acc in pre_retentions.items():
            if prev_dom == current_domain:
                continue
            vt, vl = assistant.domain_val_sets[prev_dom]
            new_acc = assistant.evaluate_task_free(vt, vl)
            drop = old_acc - new_acc
            drops[prev_dom] = round(drop, 4)
            max_drop = max(max_drop, drop)
        return (max_drop <= self.max_drop_tolerance), max_drop, drops
