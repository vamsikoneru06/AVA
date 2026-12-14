"""Pure-NumPy neural network layers, LoRA adapters, and Adam optimizer."""
import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def relu_deriv(x: np.ndarray) -> np.ndarray:
    return (x > 0.0).astype(np.float64)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def cross_entropy_loss_and_grad(logits: np.ndarray, y: np.ndarray):
    """Computes mean cross-entropy loss and gradient w.r.t. logits."""
    n = logits.shape[0]
    probs = softmax(logits)
    loss = -np.mean(np.log(probs[np.arange(n), y] + 1e-12))
    d_logits = probs.copy()
    d_logits[np.arange(n), y] -= 1.0
    d_logits /= n
    return loss, d_logits, probs


class LoRALinear:
    """
    Linear layer with optional modular Low-Rank Adapters (LoRA):
        y = x @ W + b + (alpha / r) * (x @ A_d @ B_d)
    Base weights (W, b) can be frozen or protected with EWC while per-domain
    low-rank adapters (A_d, B_d) specialize cleanly without overwriting prior domains.
    """

    def __init__(self, in_dim: int, out_dim: int, rank: int = 8, alpha: float = 8.0, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / max(rank, 1)

        # He initialization for base weights
        self.W = rng.normal(0.0, np.sqrt(2.0 / in_dim), (in_dim, out_dim))
        self.b = np.zeros((1, out_dim), dtype=np.float64)

        # Gradients for base weights
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

        # Modular domain adapters: domain_id -> {"A": (in_dim, r), "B": (r, out_dim)}
        self.adapters = {}
        self.adapter_grads = {}
        self._cache_x = None
        self._cache_domain = None

    def ensure_adapter(self, domain_id: str, seed: int = 0):
        if domain_id not in self.adapters:
            rng = np.random.default_rng(seed + abs(hash(domain_id)) % 10000)
            A = rng.normal(0.0, 0.05, (self.in_dim, self.rank))
            B = np.zeros((self.rank, self.out_dim), dtype=np.float64)
            self.adapters[domain_id] = {"A": A, "B": B}
            self.adapter_grads[domain_id] = {"dA": np.zeros_like(A), "dB": np.zeros_like(B)}

    def forward(self, x: np.ndarray, domain_id: str = None) -> np.ndarray:
        self._cache_x = x
        self._cache_domain = domain_id
        out = x @ self.W + self.b
        if domain_id is not None and domain_id in self.adapters:
            A = self.adapters[domain_id]["A"]
            B = self.adapters[domain_id]["B"]
            out = out + self.scale * ((x @ A) @ B)
        return out

    def backward(self, d_out: np.ndarray, train_base: bool = True, train_adapter: bool = True) -> np.ndarray:
        x = self._cache_x
        domain_id = self._cache_domain

        if train_base:
            self.dW = x.T @ d_out
            self.db = np.sum(d_out, axis=0, keepdims=True)
        else:
            self.dW = np.zeros_like(self.W)
            self.db = np.zeros_like(self.b)

        d_x = d_out @ self.W.T

        if domain_id is not None and domain_id in self.adapters:
            A = self.adapters[domain_id]["A"]
            B = self.adapters[domain_id]["B"]
            if train_adapter:
                h = x @ A  # (N, r)
                self.adapter_grads[domain_id]["dB"] = self.scale * (h.T @ d_out)
                self.adapter_grads[domain_id]["dA"] = self.scale * (x.T @ (d_out @ B.T))
            d_x = d_x + self.scale * ((d_out @ B.T) @ A.T)

        return d_x


class AdamOptimizer:
    """Pure-NumPy Adam optimizer keyed by parameter name."""

    def __init__(self, lr: float = 0.01, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = {}

    def step(self, name: str, param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        if name not in self.m:
            self.m[name] = np.zeros_like(param)
            self.v[name] = np.zeros_like(param)
            self.t[name] = 0
        self.t[name] += 1
        self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * grad
        self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (grad * grad)
        m_hat = self.m[name] / (1.0 - self.beta1 ** self.t[name])
        v_hat = self.v[name] / (1.0 - self.beta2 ** self.t[name])
        return param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
