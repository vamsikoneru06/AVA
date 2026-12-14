"""Task-Free OOD-Aware Prototype Router using Regularized Mahalanobis + Energy Gating."""
from dataclasses import dataclass
import numpy as np


@dataclass
class OODDecision:
    is_ood: bool
    reason: str
    energy: float
    min_maha: float
    max_cos: float
    max_prob: float


class OODPrototypeRouter:
    """
    Task-Free Domain Router & Out-of-Distribution (OOD) Gate.

    Combines two complementary views per domain:
      1. Drift-free Lexical Signature (512-dim L2-normalized word/bigram/trigram hashes)
      2. Semantic Sequence Embedding (d_model-dim base Transformer embedding)

    Routing uses Regularized Tied-Covariance Mahalanobis distance in semantic space
    plus Top-3 Exemplar Cosine similarity in both semantic & lexical spaces.
    OOD rejection combines normalized Mahalanobis distance, Energy score E(x), and
    calibrated softmax/cosine margins so unknown commands trigger clarification.
    """

    def __init__(
        self,
        temperature: float = 0.08,
        max_exemplars: int = 40,
        shrinkage: float = 0.65,
        energy_temp: float = 1.0,
    ):
        self.temperature = temperature
        self.max_exemplars = max_exemplars
        self.shrinkage = shrinkage
        self.energy_temp = energy_temp

        # domain_id -> {
        #   "sem_mean": (D,), "sem_ex": (K, D),
        #   "lex_mean": (L,), "lex_ex": (K, L), "count": int
        # }
        self.prototypes = {}
        self.inv_cov = None
        self.sem_dim = None

        # Calibrated OOD thresholds (updated automatically during Sleep)
        self.ood_maha_thresh = 2.40
        self.ood_cos_thresh = 0.22
        self.ood_energy_thresh = -3.0
        self.ood_prob_thresh = 0.28
        self.calibrated = False

    @staticmethod
    def _l2_norm_rows(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
        return (x / norms).astype(np.float32)

    @staticmethod
    def _select_diverse(feats: np.ndarray, max_k: int) -> np.ndarray:
        """Greedy farthest-first exemplar selection to cover domain sub-clusters."""
        n = feats.shape[0]
        if n <= max_k:
            return feats.copy()
        mean = np.mean(feats, axis=0)
        mean /= (np.linalg.norm(mean) + 1e-8)
        sims_to_mean = feats @ mean
        selected = [int(np.argmax(sims_to_mean))]
        min_dist = 1.0 - (feats @ feats[selected[0]])
        for _ in range(1, max_k):
            nxt = int(np.argmax(min_dist))
            selected.append(nxt)
            d = 1.0 - (feats @ feats[nxt])
            min_dist = np.minimum(min_dist, d)
        return feats[selected].copy()

    def _recompute_tied_precision(self):
        if not self.prototypes:
            self.inv_cov = None
            return
        residuals = []
        for proto in self.prototypes.values():
            ex = proto["sem_ex"].astype(np.float64)
            mu = proto["sem_mean"].astype(np.float64)
            residuals.append(ex - mu[None, :])
        R = np.vstack(residuals)
        d = R.shape[1]
        self.sem_dim = d
        n = max(R.shape[0], 1)
        cov = (R.T @ R) / float(n)
        avg_var = float(np.trace(cov)) / float(d)
        reg_cov = (1.0 - self.shrinkage) * cov + self.shrinkage * max(avg_var, 1e-4) * np.eye(d, dtype=np.float64)
        self.inv_cov = np.linalg.inv(reg_cov).astype(np.float32)

    def update_domain(self, domain_id: str, sem_cpu: np.ndarray, lex_cpu: np.ndarray, replace: bool = False):
        if sem_cpu.shape[0] == 0:
            return
        sem = self._l2_norm_rows(sem_cpu)
        lex = self._l2_norm_rows(lex_cpu)

        sem_mean = np.mean(sem, axis=0)
        sem_mean /= (np.linalg.norm(sem_mean) + 1e-8)
        lex_mean = np.mean(lex, axis=0)
        lex_mean /= (np.linalg.norm(lex_mean) + 1e-8)

        if domain_id in self.prototypes and not replace:
            old = self.prototypes[domain_id]
            total = old["count"] + sem.shape[0]
            w_old = old["count"] / float(total)
            w_new = sem.shape[0] / float(total)

            blended_sem = w_old * old["sem_mean"] + w_new * sem_mean
            blended_sem /= (np.linalg.norm(blended_sem) + 1e-8)
            blended_lex = w_old * old["lex_mean"] + w_new * lex_mean
            blended_lex /= (np.linalg.norm(blended_lex) + 1e-8)

            comb_sem = self._select_diverse(np.vstack([old["sem_ex"], sem]), self.max_exemplars)
            comb_lex = self._select_diverse(np.vstack([old["lex_ex"], lex]), self.max_exemplars)
            self.prototypes[domain_id] = {
                "sem_mean": blended_sem.astype(np.float32),
                "sem_ex": comb_sem.astype(np.float32),
                "lex_mean": blended_lex.astype(np.float32),
                "lex_ex": comb_lex.astype(np.float32),
                "count": int(total),
            }
        else:
            self.prototypes[domain_id] = {
                "sem_mean": sem_mean.astype(np.float32),
                "sem_ex": self._select_diverse(sem, self.max_exemplars).astype(np.float32),
                "lex_mean": lex_mean.astype(np.float32),
                "lex_ex": self._select_diverse(lex, self.max_exemplars).astype(np.float32),
                "count": int(sem.shape[0]),
            }
        self._recompute_tied_precision()

    def _domain_metrics(self, sem_vec: np.ndarray, lex_vec: np.ndarray):
        s = sem_vec.reshape(-1).astype(np.float32)
        s = s / (np.linalg.norm(s) + 1e-8)
        l = lex_vec.reshape(-1).astype(np.float32)
        l = l / (np.linalg.norm(l) + 1e-8)

        domains = list(self.prototypes.keys())
        scores = []
        maha_dists = []
        cos_scores = []

        d_dim = float(len(s))
        for dom in domains:
            proto = self.prototypes[dom]
            # Semantic cosine (centroid + top-3 exemplars)
            sem_c = float(np.dot(s, proto["sem_mean"]))
            sem_sims = proto["sem_ex"] @ s
            sem_top = float(np.mean(np.sort(sem_sims)[-min(3, len(sem_sims)) :]))
            sem_score = 0.50 * sem_c + 0.50 * sem_top

            # Lexical cosine (centroid + top-3 exemplars)
            lex_c = float(np.dot(l, proto["lex_mean"]))
            lex_sims = proto["lex_ex"] @ l
            lex_top = float(np.mean(np.sort(lex_sims)[-min(3, len(lex_sims)) :]))
            lex_score = 0.45 * lex_c + 0.55 * lex_top

            # Regularized Mahalanobis distance (dimension-normalized RMS)
            if self.inv_cov is not None:
                diff = s - proto["sem_mean"]
                maha_sq = float(diff @ self.inv_cov @ diff)
                norm_maha = float(np.sqrt(max(maha_sq, 0.0) / d_dim))
            else:
                norm_maha = float(np.sqrt(max(1.0 - sem_c, 0.0)))

            combined_cos = 0.35 * sem_score + 0.65 * lex_score
            # Routing score combines cosine similarity and negative Mahalanobis penalty
            route_score = combined_cos - 0.08 * norm_maha
            scores.append(route_score)
            maha_dists.append(norm_maha)
            cos_scores.append(combined_cos)

        return domains, np.array(scores, dtype=np.float64), np.array(maha_dists), np.array(cos_scores)

    def route_single(self, sem_vec: np.ndarray, lex_vec: np.ndarray):
        if not self.prototypes:
            return None, {}, {"min_maha": 999.0, "max_cos": 0.0}

        domains, scores, maha_dists, cos_scores = self._domain_metrics(sem_vec, lex_vec)
        shifted = (scores - np.max(scores)) / max(self.temperature, 1e-4)
        exp_s = np.exp(shifted)
        probs = exp_s / np.sum(exp_s)

        best_idx = int(np.argmax(probs))
        weights = {dom: float(probs[i]) for i, dom in enumerate(domains)}
        stats = {
            "min_maha": float(np.min(maha_dists)),
            "max_cos": float(np.max(cos_scores)),
            "best_score": float(scores[best_idx]),
        }
        return domains[best_idx], weights, stats

    def compute_energy(self, logits_1d: np.ndarray) -> float:
        t = self.energy_temp
        scaled = logits_1d.astype(np.float64) / t
        m = float(np.max(scaled))
        return float(-t * (m + np.log(np.sum(np.exp(scaled - m)))))

    def calibrate_ood(self, sem_vecs: np.ndarray, lex_vecs: np.ndarray, logits: np.ndarray):
        """Calibrates OOD thresholds via leave-one-out prototype statistics."""
        if len(sem_vecs) == 0 or not self.prototypes:
            return
        mahas, coss, energies, max_probs = [], [], [], []
        for i in range(len(sem_vecs)):
            s = sem_vecs[i].reshape(-1).astype(np.float32)
            s = s / (np.linalg.norm(s) + 1e-8)
            l = lex_vecs[i].reshape(-1).astype(np.float32)
            l = l / (np.linalg.norm(l) + 1e-8)
            d_dim = float(len(s))

            best_maha, best_cos = 999.0, -1.0
            for proto in self.prototypes.values():
                sem_c = float(np.dot(s, proto["sem_mean"]))
                sem_sims = proto["sem_ex"] @ s
                # Exclude exact self-match if present in exemplars
                sem_non_self = sem_sims[sem_sims < 0.999]
                if len(sem_non_self) == 0:
                    sem_non_self = sem_sims
                sem_top = float(np.mean(np.sort(sem_non_self)[-min(3, len(sem_non_self)) :]))
                sem_score = 0.50 * sem_c + 0.50 * sem_top

                lex_c = float(np.dot(l, proto["lex_mean"]))
                lex_sims = proto["lex_ex"] @ l
                lex_non_self = lex_sims[lex_sims < 0.999]
                if len(lex_non_self) == 0:
                    lex_non_self = lex_sims
                lex_top = float(np.mean(np.sort(lex_non_self)[-min(3, len(lex_non_self)) :]))
                lex_score = 0.45 * lex_c + 0.55 * lex_top

                if self.inv_cov is not None:
                    diff = s - proto["sem_mean"]
                    maha = float(np.sqrt(max(float(diff @ self.inv_cov @ diff), 0.0) / d_dim))
                else:
                    maha = float(np.sqrt(max(1.0 - sem_c, 0.0)))
                best_maha = min(best_maha, maha)
                best_cos = max(best_cos, 0.35 * sem_score + 0.65 * lex_score)

            mahas.append(best_maha)
            coss.append(best_cos)
            l_i = logits[i]
            energies.append(self.compute_energy(l_i))
            sh = l_i - np.max(l_i)
            p = np.exp(sh) / np.sum(np.exp(sh))
            max_probs.append(float(np.max(p)))

        m_arr = np.array(mahas)
        c_arr = np.array(coss)
        e_arr = np.array(energies)
        p_arr = np.array(max_probs)

        self.ood_maha_thresh = float(np.percentile(m_arr, 98) + 0.25 * np.std(m_arr) + 0.15)
        self.ood_cos_thresh = float(np.clip(np.percentile(c_arr, 5), 0.24, 0.43))
        self.ood_energy_thresh = float(np.percentile(e_arr, 92) + 0.20 * np.std(e_arr) + 0.15)
        self.ood_prob_thresh = float(np.clip(np.percentile(p_arr, 5) * 0.75, 0.18, 0.40))
        self.calibrated = True

    def check_ood(self, stats: dict, logits_1d: np.ndarray, probs_1d: np.ndarray) -> OODDecision:
        energy = self.compute_energy(logits_1d)
        min_maha = float(stats.get("min_maha", 999.0))
        max_cos = float(stats.get("max_cos", 0.0))
        max_prob = float(np.max(probs_1d)) if len(probs_1d) > 0 else 0.0

        reasons = []
        if min_maha > self.ood_maha_thresh:
            reasons.append(f"high_maha({min_maha:.2f}>{self.ood_maha_thresh:.2f})")
        if max_cos < self.ood_cos_thresh:
            reasons.append(f"low_proto_cos({max_cos:.2f}<{self.ood_cos_thresh:.2f})")
        if self.calibrated and energy > self.ood_energy_thresh and max_prob < 0.65:
            reasons.append(f"high_energy({energy:.2f}>{self.ood_energy_thresh:.2f})")
        if max_prob < self.ood_prob_thresh:
            reasons.append(f"low_conf({max_prob:.2f}<{self.ood_prob_thresh:.2f})")

        is_ood = (
            (max_cos < self.ood_cos_thresh)
            or (min_maha > self.ood_maha_thresh and max_prob < 0.72)
            or (len(reasons) >= 2)
        )
        return OODDecision(
            is_ood=bool(is_ood),
            reason=", ".join(reasons) if reasons else "in_distribution",
            energy=energy,
            min_maha=min_maha,
            max_cos=max_cos,
            max_prob=max_prob,
        )

    def export_state(self) -> dict:
        out = {
            "router_ood_maha_thresh": np.array([self.ood_maha_thresh], dtype=np.float32),
            "router_ood_cos_thresh": np.array([self.ood_cos_thresh], dtype=np.float32),
            "router_ood_energy_thresh": np.array([self.ood_energy_thresh], dtype=np.float32),
            "router_ood_prob_thresh": np.array([self.ood_prob_thresh], dtype=np.float32),
            "router_calibrated": np.array([1 if self.calibrated else 0], dtype=np.int64),
        }
        if self.inv_cov is not None:
            out["router_inv_cov"] = self.inv_cov
        for dom, proto in self.prototypes.items():
            out[f"proto_{dom}_sem_mean"] = proto["sem_mean"]
            out[f"proto_{dom}_sem_ex"] = proto["sem_ex"]
            out[f"proto_{dom}_lex_mean"] = proto["lex_mean"]
            out[f"proto_{dom}_lex_ex"] = proto["lex_ex"]
            out[f"proto_{dom}_count"] = np.array([proto["count"]], dtype=np.int64)
        return out

    def load_state(self, npz_data):
        self.prototypes = {}
        for key in npz_data.files:
            if key.startswith("proto_") and key.endswith("_sem_mean"):
                dom = key[len("proto_") : -len("_sem_mean")]
                self.prototypes[dom] = {
                    "sem_mean": npz_data[key],
                    "sem_ex": npz_data[f"proto_{dom}_sem_ex"],
                    "lex_mean": npz_data[f"proto_{dom}_lex_mean"],
                    "lex_ex": npz_data[f"proto_{dom}_lex_ex"],
                    "count": int(npz_data[f"proto_{dom}_count"][0]),
                }
        if "router_inv_cov" in npz_data.files:
            self.inv_cov = npz_data["router_inv_cov"]
        else:
            self._recompute_tied_precision()
        if "router_ood_maha_thresh" in npz_data.files:
            self.ood_maha_thresh = float(npz_data["router_ood_maha_thresh"][0])
            self.ood_cos_thresh = float(npz_data["router_ood_cos_thresh"][0])
            self.ood_energy_thresh = float(npz_data["router_ood_energy_thresh"][0])
            self.ood_prob_thresh = float(npz_data["router_ood_prob_thresh"][0])
            self.calibrated = bool(int(npz_data["router_calibrated"][0]))
