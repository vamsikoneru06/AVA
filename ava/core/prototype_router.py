"""Task-Free Prototype Router using Regularized Cosine + Nearest-Prototype Scoring."""
import numpy as np


class TaskFreePrototypeRouter:
    """
    Eliminates manual `domain_id` selection at inference time.
    Stores each domain's L2-normalized centroid (mu_d) and sub-cluster
    exemplar prototypes so high-dimensional sparse hashed utterances route
    accurately to their matching Orthogonal LoRA expert(s).
    """

    def __init__(self, temperature: float = 0.08, max_exemplars: int = 30):
        self.temperature = temperature
        self.max_exemplars = max_exemplars
        self.prototypes = {}  # domain_id -> {"mean": np.ndarray, "exemplars": np.ndarray, "count": int}

    def update_domain(self, domain_id: str, features_cpu: np.ndarray):
        if features_cpu.shape[0] == 0:
            return
        norms = np.linalg.norm(features_cpu, axis=1, keepdims=True) + 1e-8
        feats = (features_cpu / norms).astype(np.float32)

        mean = np.mean(feats, axis=0)
        mean /= (np.linalg.norm(mean) + 1e-8)

        if domain_id in self.prototypes:
            old = self.prototypes[domain_id]
            total = old["count"] + feats.shape[0]
            w_old = old["count"] / total
            w_new = feats.shape[0] / total
            blended_mean = w_old * old["mean"] + w_new * mean
            blended_mean /= (np.linalg.norm(blended_mean) + 1e-8)
            combined_ex = np.vstack([old["exemplars"], feats])
            if combined_ex.shape[0] > self.max_exemplars:
                step = max(1, combined_ex.shape[0] // self.max_exemplars)
                combined_ex = combined_ex[::step][: self.max_exemplars]
            self.prototypes[domain_id] = {
                "mean": blended_mean.astype(np.float32),
                "exemplars": combined_ex.astype(np.float32),
                "count": total,
            }
        else:
            ex = feats[: self.max_exemplars]
            self.prototypes[domain_id] = {
                "mean": mean.astype(np.float32),
                "exemplars": ex.astype(np.float32),
                "count": int(feats.shape[0]),
            }

    def route_single(self, feat_cpu: np.ndarray):
        if not self.prototypes:
            return None, {}

        f = feat_cpu.reshape(-1).astype(np.float32)
        f = f / (np.linalg.norm(f) + 1e-8)

        domains = list(self.prototypes.keys())
        scores = []
        for dom in domains:
            proto = self.prototypes[dom]
            centroid_sim = float(np.dot(f, proto["mean"]))
            # Top-3 nearest exemplar cosine similarity inside the domain
            sims = proto["exemplars"] @ f
            top_k = np.sort(sims)[-min(3, len(sims)) :]
            exemplar_sim = float(np.mean(top_k))
            scores.append(0.55 * centroid_sim + 0.45 * exemplar_sim)

        scores = np.array(scores, dtype=np.float64)
        shifted = (scores - np.max(scores)) / max(self.temperature, 1e-4)
        exp_s = np.exp(shifted)
        probs = exp_s / np.sum(exp_s)

        best_idx = int(np.argmax(probs))
        weights = {dom: float(probs[i]) for i, dom in enumerate(domains)}
        return domains[best_idx], weights

    def export_state(self) -> dict:
        out = {}
        for dom, proto in self.prototypes.items():
            out[f"proto_{dom}_mean"] = proto["mean"]
            out[f"proto_{dom}_exemplars"] = proto["exemplars"]
            out[f"proto_{dom}_count"] = np.array([proto["count"]], dtype=np.int64)
        return out

    def load_state(self, npz_data):
        self.prototypes = {}
        for key in npz_data.files:
            if key.startswith("proto_") and key.endswith("_mean"):
                dom = key[len("proto_") : -len("_mean")]
                self.prototypes[dom] = {
                    "mean": npz_data[key],
                    "exemplars": npz_data[f"proto_{dom}_exemplars"],
                    "count": int(npz_data[f"proto_{dom}_count"][0]),
                }