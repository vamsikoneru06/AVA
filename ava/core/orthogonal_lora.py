"""From-scratch Orthogonal Subspace LoRA (O-LoRA), Dynamic Expanding Head, and Adam."""
import numpy as np


def relu(xp, x):
    return xp.maximum(0.0, x)


def relu_deriv(xp, x):
    return (x > 0.0).astype(x.dtype)


def softmax(xp, logits):
    shifted = logits - xp.max(logits, axis=1, keepdims=True)
    exp_z = xp.exp(shifted)
    return exp_z / xp.sum(exp_z, axis=1, keepdims=True)


def cross_entropy_loss_and_grad(xp, logits, y):
    n = logits.shape[0]
    probs = softmax(xp, logits)
    idx = xp.arange(n)
    loss = -xp.mean(xp.log(probs[idx, y] + 1e-12))
    d_logits = probs.copy()
    d_logits[idx, y] -= 1.0
    d_logits /= float(n)
    return float(loss), d_logits, probs


class OrthogonalLoRALinear:
    """
    Linear layer with per-domain Low-Rank Adapters constrained to the
    orthogonal complement of prior domain subspaces:
        y = x @ W + b + (alpha / r) * ((x @ A_d) @ B_d)
    When a domain finishes training, its dominant input/adapter directions are
    extracted via SVD and appended to `U_basis`. New adapters are projected via:
        A_new <- A_new - U_basis @ (U_basis.T @ A_new)
    guaranteeing near-zero interference with earlier domains.
    """

    def __init__(self, backend, in_dim: int, out_dim: int, rank: int = 8, alpha: float = 8.0, seed: int = 42):
        self.backend = backend
        self.xp = backend.xp
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / max(rank, 1)

        rng = np.random.default_rng(seed)
        W_init = rng.normal(0.0, np.sqrt(2.0 / in_dim), (in_dim, out_dim))
        self.W = backend.array(W_init)
        self.b = backend.zeros((1, out_dim))
        self.dW = backend.zeros((in_dim, out_dim))
        self.db = backend.zeros((1, out_dim))

        # Per-domain adapters: domain_id -> {"A": (in_dim, r), "B": (r, out_dim)}
        self.adapters = {}
        self.adapter_grads = {}
        # Orthonormal basis of past domains' A-subspaces: (in_dim, k)
        self.U_basis = None
        self._cache_x = None
        self._cache_domain = None

    def ensure_adapter(self, domain_id: str, seed: int = 0):
        if domain_id not in self.adapters:
            rng = np.random.default_rng(seed + abs(hash(domain_id)) % 10000)
            A_np = rng.normal(0.0, 0.05, (self.in_dim, self.rank))
            A = self.backend.array(A_np)
            A = self.project_orthogonal(A)
            B = self.backend.zeros((self.rank, self.out_dim))
            self.adapters[domain_id] = {"A": A, "B": B}
            self.adapter_grads[domain_id] = {
                "dA": self.backend.zeros((self.in_dim, self.rank)),
                "dB": self.backend.zeros((self.rank, self.out_dim)),
            }

    def project_orthogonal(self, A):
        """Projects columns of A onto the orthogonal complement of U_basis."""
        if self.U_basis is None or self.U_basis.shape[1] == 0:
            return A
        proj = self.U_basis @ (self.U_basis.T @ A)
        return A - proj

    def lock_domain_subspace(self, domain_id: str, max_basis_dim: int = 128):
        """
        Extracts orthonormal column space of adapter A_d and merges it into
        U_basis via SVD so future domains remain orthogonal to this domain.
        """
        if domain_id not in self.adapters:
            return
        A_cpu = self.backend.to_cpu(self.adapters[domain_id]["A"]).astype(np.float64)
        if self.U_basis is not None:
            U_prev = self.backend.to_cpu(self.U_basis).astype(np.float64)
            combined = np.hstack([U_prev, A_cpu])
        else:
            combined = A_cpu
        U, S, _ = np.linalg.svd(combined, full_matrices=False)
        keep = S > 1e-6
        U_kept = U[:, keep]
        if U_kept.shape[1] > max_basis_dim:
            U_kept = U_kept[:, :max_basis_dim]
        self.U_basis = self.backend.array(U_kept)

    def forward(self, x, domain_id: str = None, domain_weights: dict = None):
        """
        Forward pass supporting:
          - explicit `domain_id` (training / consolidation)
          - task-free soft mixture `domain_weights` = {domain: weight} (inference)
          - base-only if both are None
        """
        self._cache_x = x
        self._cache_domain = domain_id
        out = x @ self.W + self.b

        if domain_weights is not None:
            for dom, w in domain_weights.items():
                if dom in self.adapters and w > 1e-4:
                    A = self.adapters[dom]["A"]
                    B = self.adapters[dom]["B"]
                    out = out + (float(w) * self.scale) * ((x @ A) @ B)
        elif domain_id is not None and domain_id in self.adapters:
            A = self.adapters[domain_id]["A"]
            B = self.adapters[domain_id]["B"]
            out = out + self.scale * ((x @ A) @ B)
        return out

    def backward(self, d_out, train_base: bool = True, train_adapter: bool = True):
        x = self._cache_x
        domain_id = self._cache_domain

        if train_base:
            self.dW = x.T @ d_out
            self.db = self.xp.sum(d_out, axis=0, keepdims=True)
        else:
            self.dW = self.backend.zeros(self.W.shape)
            self.db = self.backend.zeros(self.b.shape)

        d_x = d_out @ self.W.T

        if domain_id is not None and domain_id in self.adapters:
            A = self.adapters[domain_id]["A"]
            B = self.adapters[domain_id]["B"]
            if train_adapter:
                h = x @ A
                dB = self.scale * (h.T @ d_out)
                dA = self.scale * (x.T @ (d_out @ B.T))
                # Also project gradient dA into orthogonal complement
                dA = self.project_orthogonal(dA)
                self.adapter_grads[domain_id]["dB"] = dB
                self.adapter_grads[domain_id]["dA"] = dA
            d_x = d_x + self.scale * ((d_out @ B.T) @ A.T)

        return d_x


class DynamicExpandingHead:
    """
    Cosine-Normalized Class-Incremental Output Head with Weight Imprinting.
    Normalizes class columns of W (or uses standard linear when `cosine=False`)
    to prevent recency/weight-norm bias when new classes are added sequentially.
    """

    def __init__(self, backend, in_dim: int, initial_classes: int = 0, scale: float = 10.0, cosine: bool = True, seed: int = 43):
        self.backend = backend
        self.xp = backend.xp
        self.in_dim = in_dim
        self.num_classes = initial_classes
        self.scale = scale
        self.cosine = cosine
        self.rng = np.random.default_rng(seed)

        if initial_classes > 0:
            W_init = self.rng.normal(0.0, np.sqrt(1.0 / in_dim), (in_dim, initial_classes))
            self.W = backend.array(W_init)
            self.b = backend.zeros((1, initial_classes))
        else:
            self.W = backend.zeros((in_dim, 0))
            self.b = backend.zeros((1, 0))

        self.dW = backend.zeros(self.W.shape)
        self.db = backend.zeros(self.b.shape)
        self._cache_x = None
        self._cache_x_norm = None
        self._cache_w_norm = None
        self._cache_x_hat = None
        self._cache_w_hat = None

    def expand_to(self, target_classes: int, imprinted_cols=None):
        """Expands output head from `num_classes` to `target_classes`."""
        if target_classes <= self.num_classes:
            return
        added = target_classes - self.num_classes
        if imprinted_cols is not None:
            new_W = self.backend.array(imprinted_cols)
        else:
            new_W = self.backend.array(
                self.rng.normal(0.0, np.sqrt(1.0 / self.in_dim), (self.in_dim, added))
            )
        new_b = self.backend.zeros((1, added))

        if self.num_classes == 0:
            self.W = new_W
            self.b = new_b
        else:
            self.W = self.xp.concatenate([self.W, new_W], axis=1)
            self.b = self.xp.concatenate([self.b, new_b], axis=1)

        self.num_classes = target_classes
        self.dW = self.backend.zeros(self.W.shape)
        self.db = self.backend.zeros(self.b.shape)

    def forward(self, x):
        self._cache_x = x
        if not self.cosine:
            return x @ self.W + self.b
        eps = 1e-8
        x_norm = self.xp.sqrt(self.xp.sum(x * x, axis=1, keepdims=True) + eps)
        w_norm = self.xp.sqrt(self.xp.sum(self.W * self.W, axis=0, keepdims=True) + eps)
        x_hat = x / x_norm
        w_hat = self.W / w_norm
        self._cache_x_norm = x_norm
        self._cache_w_norm = w_norm
        self._cache_x_hat = x_hat
        self._cache_w_hat = w_hat
        return self.scale * (x_hat @ w_hat)

    def backward(self, d_out):
        if not self.cosine:
            self.dW = self._cache_x.T @ d_out
            self.db = self.xp.sum(d_out, axis=0, keepdims=True)
            return d_out @ self.W.T

        self.db = self.backend.zeros(self.b.shape)
        d_scaled = self.scale * d_out

        # Exact derivative through L2 normalization for W_hat
        d_w_hat = self._cache_x_hat.T @ d_scaled
        dot_w = self.xp.sum(d_w_hat * self._cache_w_hat, axis=0, keepdims=True)
        self.dW = (d_w_hat - self._cache_w_hat * dot_w) / self._cache_w_norm

        # Exact derivative through L2 normalization for x_hat
        d_x_hat = d_scaled @ self._cache_w_hat.T
        dot_x = self.xp.sum(d_x_hat * self._cache_x_hat, axis=1, keepdims=True)
        d_x = (d_x_hat - self._cache_x_hat * dot_x) / self._cache_x_norm
        return d_x


class AdamOptimizer:
    """GPU/CPU-transparent Adam optimizer that handles dynamically expanding shapes."""

    def __init__(self, backend, lr: float = 0.012, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.backend = backend
        self.xp = backend.xp
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = {}

    def _align_state(self, state, target_shape):
        if state.shape == target_shape:
            return state
        # Preserve existing moments when dynamic head expands columns
        new_state = self.backend.zeros(target_shape)
        r = min(state.shape[0], target_shape[0])
        c = min(state.shape[1], target_shape[1])
        new_state[:r, :c] = state[:r, :c]
        return new_state

    def step(self, name: str, param, grad):
        if name not in self.m:
            self.m[name] = self.backend.zeros(param.shape)
            self.v[name] = self.backend.zeros(param.shape)
            self.t[name] = 0
        else:
            self.m[name] = self._align_state(self.m[name], param.shape)
            self.v[name] = self._align_state(self.v[name], param.shape)

        self.t[name] += 1
        self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * grad
        self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (grad * grad)
        m_hat = self.m[name] / (1.0 - self.beta1 ** self.t[name])
        v_hat = self.v[name] / (1.0 - self.beta2 ** self.t[name])
        return param - self.lr * m_hat / (self.xp.sqrt(v_hat) + self.eps)