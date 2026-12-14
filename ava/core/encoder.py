"""From-scratch Sequence Transformer Encoder with RoPE, LayerNorm, Orthogonal LoRA, and Cosine Head."""
import re
import hashlib
import zlib
import math
import numpy as np


# ============================================================================
# 1. Deterministic Zero-Vocab Subword Sequence + Lexical Tokenizer
# ============================================================================

class SequenceTokenizer:
    """
    Converts arbitrary raw text (including personal slang and unseen words) into:
      1. Token sequence tensor X_seq: (B, L, token_dim) preserving word order & local bigrams
      2. Attention padding mask:     (B, L) in {0.0, 1.0}
      3. Utterance lexical vector:   (B, lex_dim) for Wake-mode fast weights & drift-free routing
    Uses signed MD5 feature hashing per token (zero fixed vocabulary table).
    """

    def __init__(self, max_len: int = 24, token_dim: int = 512, lex_dim: int = 1024):
        self.max_len = max_len
        self.token_dim = token_dim
        self.lex_dim = lex_dim
        self._tok_cache = {}
        self._lex_cache = {}

    @staticmethod
    def _clean_words(text: str):
        cleaned = re.sub(r"[^a-z0-9\s'_\-]", " ", text.lower()).strip()
        return cleaned.split()

    @staticmethod
    def _hash_feature(feature: str, dim: int):
        h = hashlib.md5(feature.encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        return idx, sign

    def _encode_word_token(self, word: str, prev_word: str = None) -> np.ndarray:
        key = (word, prev_word)
        cached = self._tok_cache.get(key)
        if cached is not None:
            return cached

        vec = np.zeros(self.token_dim, dtype=np.float32)
        idx, s = self._hash_feature(f"w:{word}", self.token_dim)
        vec[idx] += s * 2.2

        if prev_word is not None:
            idx, s = self._hash_feature(f"p:{prev_word}_{word}", self.token_dim)
            vec[idx] += s * 1.1

        padded = f"<{word}>"
        for i in range(len(padded) - 2):
            idx, s = self._hash_feature(f"c3:{padded[i:i+3]}", self.token_dim)
            vec[idx] += s * 0.55
        for i in range(len(padded) - 3):
            idx, s = self._hash_feature(f"c4:{padded[i:i+4]}", self.token_dim)
            vec[idx] += s * 0.40

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        if len(self._tok_cache) < 20000:
            self._tok_cache[key] = vec
        return vec

    def encode_lex_one(self, text: str) -> np.ndarray:
        cached = self._lex_cache.get(text)
        if cached is not None:
            return cached

        vec = np.zeros(self.lex_dim, dtype=np.float32)
        words = self._clean_words(text)
        if not words:
            return vec

        for w in words:
            idx, s = self._hash_feature(f"w:{w}", self.lex_dim)
            vec[idx] += s * 2.0
        for i in range(len(words) - 1):
            idx, s = self._hash_feature(f"b:{words[i]}_{words[i+1]}", self.lex_dim)
            vec[idx] += s * 1.6
        for w in words:
            padded = f"<{w}>"
            for i in range(len(padded) - 2):
                idx, s = self._hash_feature(f"c3:{padded[i:i+3]}", self.lex_dim)
                vec[idx] += s * 0.45

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        if len(self._lex_cache) < 20000:
            self._lex_cache[text] = vec
        return vec

    def encode_lex_batch(self, texts) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.lex_dim), dtype=np.float32)
        return np.vstack([self.encode_lex_one(t) for t in texts])

    def encode_batch(self, texts):
        """Returns (X_seq [B, L, token_dim], mask [B, L], X_lex [B, lex_dim])."""
        b = len(texts)
        if b == 0:
            return (
                np.zeros((0, 1, self.token_dim), dtype=np.float32),
                np.zeros((0, 1), dtype=np.float32),
                np.zeros((0, self.lex_dim), dtype=np.float32),
            )

        tokenized = [self._clean_words(t)[: self.max_len] for t in texts]
        seq_len = max(1, max(len(w) for w in tokenized))
        X_seq = np.zeros((b, seq_len, self.token_dim), dtype=np.float32)
        mask = np.zeros((b, seq_len), dtype=np.float32)

        for i, words in enumerate(tokenized):
            if not words:
                mask[i, 0] = 1.0  # safe non-zero denominator in pooling
                continue
            for t, w in enumerate(words):
                prev_w = words[t - 1] if t > 0 else None
                X_seq[i, t] = self._encode_word_token(w, prev_w)
                mask[i, t] = 1.0

        X_lex = self.encode_lex_batch(texts)
        return X_seq, mask, X_lex


# ============================================================================
# 2. Elementary Activations, Losses, and RoPE Primitives (Exact Calculus)
# ============================================================================

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def gelu_forward(xp, x):
    """Tanh-approximated GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))."""
    c = x.dtype.type(0.044715)
    k = x.dtype.type(_SQRT_2_OVER_PI)
    half = x.dtype.type(0.5)
    one = x.dtype.type(1.0)
    u = k * (x + c * (x * x * x))
    t = xp.tanh(u)
    return half * x * (one + t)


def gelu_backward(xp, x, d_out):
    c = x.dtype.type(0.044715)
    three_c = x.dtype.type(3.0 * 0.044715)
    k = x.dtype.type(_SQRT_2_OVER_PI)
    half = x.dtype.type(0.5)
    one = x.dtype.type(1.0)
    x2 = x * x
    u = k * (x + c * x2 * x)
    t = xp.tanh(u)
    sech2 = one - t * t
    du_dx = k * (one + three_c * x2)
    deriv = half * (one + t) + half * x * sech2 * du_dx
    return d_out * deriv


def softmax(xp, logits, axis: int = -1):
    shifted = logits - xp.max(logits, axis=axis, keepdims=True)
    exp_z = xp.exp(shifted)
    return exp_z / xp.sum(exp_z, axis=axis, keepdims=True)


def cross_entropy_loss_and_grad(xp, logits, y, label_smoothing: float = 0.0):
    """Exact cross-entropy (with optional label smoothing) loss and gradient w.r.t. logits."""
    n, c = logits.shape
    probs = softmax(xp, logits, axis=1)
    idx = xp.arange(n)
    log_probs = xp.log(probs + 1e-12)

    if label_smoothing > 0.0 and c > 1:
        eps = float(label_smoothing)
        smooth_loss = -xp.mean(log_probs, axis=1)
        nll = -log_probs[idx, y]
        loss = xp.mean((1.0 - eps) * nll + eps * smooth_loss)
        target = xp.full_like(probs, eps / float(c))
        target[idx, y] += (1.0 - eps)
        d_logits = (probs - target) / float(n)
    else:
        loss = -xp.mean(log_probs[idx, y])
        d_logits = probs.copy()
        d_logits[idx, y] -= 1.0
        d_logits /= float(n)
    return float(loss), d_logits, probs


def kl_distill_loss_and_grad(xp, student_logits, teacher_logits, temperature: float = 2.0):
    """
    Knowledge Distillation KL loss:
        L_kd = T^2 * mean_b sum_c p_T(c) * (log p_T(c) - log p_S(c))
    Exact gradient w.r.t. student_logits: (T / B) * (p_S - p_T).
    """
    n = student_logits.shape[0]
    t = float(temperature)
    p_s = softmax(xp, student_logits / t, axis=1)
    p_t = softmax(xp, teacher_logits / t, axis=1)
    loss = (t * t) * float(xp.mean(xp.sum(p_t * (xp.log(p_t + 1e-12) - xp.log(p_s + 1e-12)), axis=1)))
    d_student = (t / float(n)) * (p_s - p_t)
    return loss, d_student


def rope_angles(xp, seq_len: int, head_dim: int, base: float = 10000.0, dtype=np.float32):
    half_d = head_dim // 2
    inv_freq = 1.0 / (base ** (xp.arange(0, half_d, dtype=xp.float64) / float(half_d)))
    pos = xp.arange(seq_len, dtype=xp.float64)
    angles = xp.outer(pos, inv_freq)  # (L, half_d)
    angles_full = xp.concatenate([angles, angles], axis=-1)  # (L, head_dim)
    cos = xp.cos(angles_full).astype(dtype)[None, None, :, :]
    sin = xp.sin(angles_full).astype(dtype)[None, None, :, :]
    return cos, sin


def _rotate_half(xp, x):
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return xp.concatenate([-x2, x1], axis=-1)


def apply_rope(xp, x, cos, sin):
    return x * cos + _rotate_half(xp, x) * sin


def apply_rope_backward(xp, d_out, cos, sin):
    return d_out * cos - _rotate_half(xp, d_out) * sin


# ============================================================================
# 3. Neural Layers with Exact Analytical Backprop & SVD Orthogonality
# ============================================================================

class LayerNorm:
    """Layer Normalization along the last dimension with exact analytical backward pass."""

    def __init__(self, backend, dim: int, eps: float = 1e-5):
        self.backend = backend
        self.xp = backend.xp
        self.dim = dim
        self.eps = eps
        self.gamma = backend.ones((1, dim))
        self.beta = backend.zeros((1, dim))
        self.dgamma = backend.zeros((1, dim))
        self.dbeta = backend.zeros((1, dim))
        self._cache = None

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.reshape(-1, self.dim)
        mean = self.xp.mean(x2d, axis=1, keepdims=True)
        diff = x2d - mean
        var = self.xp.mean(diff * diff, axis=1, keepdims=True)
        inv_std = 1.0 / self.xp.sqrt(var + self.eps)
        x_hat = diff * inv_std
        out = x_hat * self.gamma + self.beta
        self._cache = (x_hat, inv_std, orig_shape)
        return out.reshape(orig_shape)

    def backward(self, d_out, train_params: bool = True):
        x_hat, inv_std, orig_shape = self._cache
        dy = d_out.reshape(-1, self.dim)
        if train_params:
            self.dgamma = self.xp.sum(dy * x_hat, axis=0, keepdims=True)
            self.dbeta = self.xp.sum(dy, axis=0, keepdims=True)
        else:
            self.dgamma = self.backend.zeros(self.gamma.shape)
            self.dbeta = self.backend.zeros(self.beta.shape)

        dx_hat = dy * self.gamma
        d = float(self.dim)
        sum_dxh = self.xp.sum(dx_hat, axis=1, keepdims=True)
        sum_dxh_xh = self.xp.sum(dx_hat * x_hat, axis=1, keepdims=True)
        dx2d = (inv_std / d) * (d * dx_hat - sum_dxh - x_hat * sum_dxh_xh)
        return dx2d.reshape(orig_shape)


class OrthogonalLoRALinear:
    """
    Linear layer supporting 2D (N, in_dim) or 3D (B, L, in_dim) inputs with
    Orthogonal Subspace Low-Rank Adapters (O-LoRA):
        y = x @ W + b + sum_d w_d * (alpha / r) * ((x @ A_d) @ B_d)
    """

    def __init__(
        self,
        backend,
        in_dim: int,
        out_dim: int,
        rank: int = 8,
        alpha: float = 12.0,
        use_bias: bool = True,
        seed: int = 42,
    ):
        self.backend = backend
        self.xp = backend.xp
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.alpha = alpha
        self.scale = (alpha / float(rank)) if rank > 0 else 0.0
        self.use_bias = use_bias

        rng = np.random.default_rng(seed)
        W_init = rng.normal(0.0, np.sqrt(1.0 / in_dim), (in_dim, out_dim))
        self.W = backend.array(W_init)
        self.b = backend.zeros((1, out_dim))
        self.dW = backend.zeros((in_dim, out_dim))
        self.db = backend.zeros((1, out_dim))

        self.adapters = {}
        self.adapter_grads = {}
        self.U_basis = None
        self._cache_x2d = None
        self._cache_orig_shape = None
        self._cache_domain = None
        self._cache_weights = None

    def ensure_adapter(self, domain_id: str, seed: int = 0):
        if self.rank <= 0 or domain_id in self.adapters:
            return
        dom_hash = zlib.crc32(domain_id.encode("utf-8")) % 100000
        rng = np.random.default_rng(seed + dom_hash)
        A_np = rng.normal(0.0, 0.05, (self.in_dim, self.rank))
        A = self.project_orthogonal(self.backend.array(A_np))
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
        # Apply double Gram-Schmidt / projection for strict machine precision
        proj = self.U_basis @ (self.U_basis.T @ A)
        A_perp = A - proj
        proj2 = self.U_basis @ (self.U_basis.T @ A_perp)
        return A_perp - proj2

    def lock_domain_subspace(self, domain_id: str, max_basis_ratio: float = 0.75):
        """
        Extracts orthonormal column space of A_d via FP64 SVD and appends it to U_basis.
        Caps basis size at floor(max_basis_ratio * in_dim) so scaling to 50-100 intents
        never exhausts the available null space.
        """
        if self.rank <= 0 or domain_id not in self.adapters:
            return
        A_cpu = self.backend.to_cpu(self.adapters[domain_id]["A"]).astype(np.float64)
        if np.linalg.norm(A_cpu) < 1e-12:
            return
        if self.U_basis is not None and self.U_basis.shape[1] > 0:
            U_prev = self.backend.to_cpu(self.U_basis).astype(np.float64)
            combined = np.hstack([U_prev, A_cpu])
        else:
            combined = A_cpu
        U, S, _ = np.linalg.svd(combined, full_matrices=False)
        keep = S > 1e-9
        U_kept = U[:, keep]
        max_dim = max(self.rank, int(max_basis_ratio * self.in_dim))
        if U_kept.shape[1] > max_dim:
            U_kept = U_kept[:, :max_dim]
        self.U_basis = self.backend.array(U_kept)

    def forward(self, x, domain_id: str = None, domain_weights: dict = None):
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_dim)
        self._cache_x2d = x2d
        self._cache_orig_shape = orig_shape
        self._cache_domain = domain_id
        self._cache_weights = domain_weights

        out = x2d @ self.W
        if self.use_bias:
            out = out + self.b

        if self.rank > 0:
            if domain_weights is not None:
                for dom, w in domain_weights.items():
                    if dom in self.adapters and float(w) > 1e-4:
                        A = self.adapters[dom]["A"]
                        B = self.adapters[dom]["B"]
                        out = out + (float(w) * self.scale) * ((x2d @ A) @ B)
            elif domain_id is not None and domain_id in self.adapters:
                A = self.adapters[domain_id]["A"]
                B = self.adapters[domain_id]["B"]
                out = out + self.scale * ((x2d @ A) @ B)

        return out.reshape(orig_shape[:-1] + (self.out_dim,))

    def backward(self, d_out, train_base: bool = True, train_adapter: bool = True, project_grad: bool = True):
        x2d = self._cache_x2d
        orig_shape = self._cache_orig_shape
        domain_id = self._cache_domain
        dy = d_out.reshape(-1, self.out_dim)

        if train_base:
            self.dW = x2d.T @ dy
            self.db = self.xp.sum(dy, axis=0, keepdims=True) if self.use_bias else self.backend.zeros(self.b.shape)
        else:
            self.dW = self.backend.zeros(self.W.shape)
            self.db = self.backend.zeros(self.b.shape)

        dx = dy @ self.W.T

        if self.rank > 0 and domain_id is not None and domain_id in self.adapters:
            A = self.adapters[domain_id]["A"]
            B = self.adapters[domain_id]["B"]
            if train_adapter:
                h = x2d @ A
                dB = self.scale * (h.T @ dy)
                dA = self.scale * (x2d.T @ (dy @ B.T))
                if project_grad:
                    dA = self.project_orthogonal(dA)
                self.adapter_grads[domain_id]["dB"] = dB
                self.adapter_grads[domain_id]["dA"] = dA
            dx = dx + self.scale * ((dy @ B.T) @ A.T)

        return dx.reshape(orig_shape)


class RoPEMultiHeadAttention:
    """Multi-Head Self-Attention with Rotary Positional Embeddings (RoPE) and Orthogonal LoRA on Q, V."""

    def __init__(
        self,
        backend,
        d_model: int,
        num_heads: int = 4,
        lora_rank: int = 8,
        lora_alpha: float = 12.0,
        max_len: int = 24,
        seed: int = 42,
    ):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        assert (d_model // num_heads) % 2 == 0, "head_dim must be even for RoPE"
        self.backend = backend
        self.xp = backend.xp
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)

        self.W_q = OrthogonalLoRALinear(backend, d_model, d_model, rank=lora_rank, alpha=lora_alpha, seed=seed)
        self.W_k = OrthogonalLoRALinear(backend, d_model, d_model, rank=0, alpha=0.0, seed=seed + 1)
        self.W_v = OrthogonalLoRALinear(backend, d_model, d_model, rank=lora_rank, alpha=lora_alpha, seed=seed + 2)
        self.W_o = OrthogonalLoRALinear(backend, d_model, d_model, rank=0, alpha=0.0, seed=seed + 3)
        self._cache = None

    def forward(self, x, mask, domain_id: str = None, domain_weights: dict = None):
        b, seq_len, d = x.shape
        q = self.W_q.forward(x, domain_id=domain_id, domain_weights=domain_weights)
        k = self.W_k.forward(x)
        v = self.W_v.forward(x, domain_id=domain_id, domain_weights=domain_weights)

        qh = q.reshape(b, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        kh = k.reshape(b, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        vh = v.reshape(b, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        cos, sin = rope_angles(self.xp, seq_len, self.head_dim, dtype=x.dtype)
        q_rot = apply_rope(self.xp, qh, cos, sin)
        k_rot = apply_rope(self.xp, kh, cos, sin)

        scores = (q_rot @ k_rot.transpose(0, 1, 3, 2)) * self.inv_sqrt_d
        key_bias = (1.0 - mask)[:, None, None, :] * (-1e9)
        scores = scores + key_bias
        probs = softmax(self.xp, scores, axis=-1)

        ctx = probs @ vh
        ctx_flat = ctx.transpose(0, 2, 1, 3).reshape(b, seq_len, d)
        out = self.W_o.forward(ctx_flat)
        out = out * mask[:, :, None]

        self._cache = (mask, q_rot, k_rot, vh, probs, cos, sin, b, seq_len, d)
        return out

    def backward(self, d_out, train_base: bool = True, train_adapter: bool = True, project_grad: bool = True):
        mask, q_rot, k_rot, vh, probs, cos, sin, b, seq_len, d = self._cache
        d_out_m = d_out * mask[:, :, None]
        d_ctx_flat = self.W_o.backward(d_out_m, train_base=train_base, train_adapter=False)
        d_ctx = d_ctx_flat.reshape(b, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        d_probs = d_ctx @ vh.transpose(0, 1, 3, 2)
        d_vh = probs.transpose(0, 1, 3, 2) @ d_ctx

        dot = self.xp.sum(d_probs * probs, axis=-1, keepdims=True)
        d_scores = probs * (d_probs - dot)

        d_q_rot = (d_scores @ k_rot) * self.inv_sqrt_d
        d_k_rot = (d_scores.transpose(0, 1, 3, 2) @ q_rot) * self.inv_sqrt_d

        d_qh = apply_rope_backward(self.xp, d_q_rot, cos, sin)
        d_kh = apply_rope_backward(self.xp, d_k_rot, cos, sin)

        d_q = d_qh.transpose(0, 2, 1, 3).reshape(b, seq_len, d)
        d_k = d_kh.transpose(0, 2, 1, 3).reshape(b, seq_len, d)
        d_v = d_vh.transpose(0, 2, 1, 3).reshape(b, seq_len, d)

        dx_q = self.W_q.backward(d_q, train_base=train_base, train_adapter=train_adapter, project_grad=project_grad)
        dx_k = self.W_k.backward(d_k, train_base=train_base, train_adapter=False)
        dx_v = self.W_v.backward(d_v, train_base=train_base, train_adapter=train_adapter, project_grad=project_grad)
        return dx_q + dx_k + dx_v


class TransformerBlock:
    """Pre-LN Transformer Encoder Block with RoPE Attention + Orthogonal LoRA FFN."""

    def __init__(
        self,
        backend,
        d_model: int,
        num_heads: int = 4,
        ff_dim: int = 256,
        lora_rank: int = 8,
        lora_alpha: float = 12.0,
        max_len: int = 24,
        seed: int = 42,
    ):
        self.ln1 = LayerNorm(backend, d_model)
        self.attn = RoPEMultiHeadAttention(
            backend, d_model, num_heads=num_heads, lora_rank=lora_rank, lora_alpha=lora_alpha, max_len=max_len, seed=seed
        )
        self.ln2 = LayerNorm(backend, d_model)
        self.ff1 = OrthogonalLoRALinear(backend, d_model, ff_dim, rank=lora_rank, alpha=lora_alpha, seed=seed + 10)
        self.ff2 = OrthogonalLoRALinear(backend, ff_dim, d_model, rank=lora_rank, alpha=lora_alpha, seed=seed + 11)
        self._cache = None

    def forward(self, x, mask, domain_id: str = None, domain_weights: dict = None):
        h1_in = self.ln1.forward(x)
        attn_out = self.attn.forward(h1_in, mask, domain_id=domain_id, domain_weights=domain_weights)
        h1 = x + attn_out

        h2_in = self.ln2.forward(h1)
        ff_pre = self.ff1.forward(h2_in, domain_id=domain_id, domain_weights=domain_weights)
        ff_act = gelu_forward(x.dtype.type if False else self.ln1.xp, ff_pre)
        ff_out = self.ff2.forward(ff_act, domain_id=domain_id, domain_weights=domain_weights)
        ff_out = ff_out * mask[:, :, None]
        out = h1 + ff_out

        self._cache = (mask, ff_pre)
        return out

    def backward(self, d_out, train_base: bool = True, train_adapter: bool = True, project_grad: bool = True):
        mask, ff_pre = self._cache
        d_h1 = d_out
        d_ff_out = d_out * mask[:, :, None]

        d_ff_act = self.ff2.backward(
            d_ff_out, train_base=train_base, train_adapter=train_adapter, project_grad=project_grad
        )
        d_ff_pre = gelu_backward(self.ln1.xp, ff_pre, d_ff_act)
        d_h2_in = self.ff1.backward(
            d_ff_pre, train_base=train_base, train_adapter=train_adapter, project_grad=project_grad
        )
        d_h1 = d_h1 + self.ln2.backward(d_h2_in, train_params=train_base)

        d_h1_in = self.attn.backward(
            d_h1, train_base=train_base, train_adapter=train_adapter, project_grad=project_grad
        )
        d_x = d_h1 + self.ln1.backward(d_h1_in, train_params=train_base)
        return d_x


class AttentionMeanPooling:
    """Combines masked attention pooling and masked mean pooling over token sequences."""

    def __init__(self, backend, d_model: int, seed: int = 42):
        self.backend = backend
        self.xp = backend.xp
        self.d_model = d_model
        rng = np.random.default_rng(seed)
        self.w_pool = backend.array(rng.normal(0.0, np.sqrt(1.0 / d_model), (d_model, 1)))
        self.dw_pool = backend.zeros((d_model, 1))
        self._cache = None

    def forward(self, h, mask):
        # h: (B, L, D), mask: (B, L)
        scores = (h @ self.w_pool).squeeze(-1)  # (B, L)
        scores = scores + (1.0 - mask) * (-1e9)
        alpha = softmax(self.xp, scores, axis=1)  # (B, L)
        z_attn = self.xp.sum(h * alpha[:, :, None], axis=1)  # (B, D)

        counts = self.xp.maximum(self.xp.sum(mask, axis=1, keepdims=True), 1.0)
        z_mean = self.xp.sum(h * mask[:, :, None], axis=1) / counts
        self._cache = (h, mask, alpha, counts)
        return 0.5 * z_attn + 0.5 * z_mean

    def backward(self, d_z, train_params: bool = True):
        h, mask, alpha, counts = self._cache
        d_z_attn = 0.5 * d_z
        d_z_mean = 0.5 * d_z

        # Attention pooling gradient
        d_alpha = self.xp.sum(h * d_z_attn[:, None, :], axis=-1)  # (B, L)
        dot = self.xp.sum(d_alpha * alpha, axis=1, keepdims=True)
        d_scores = alpha * (d_alpha - dot)  # (B, L)

        if train_params:
            h_flat = h.reshape(-1, self.d_model)
            ds_flat = d_scores.reshape(-1, 1)
            self.dw_pool = h_flat.T @ ds_flat
        else:
            self.dw_pool = self.backend.zeros(self.w_pool.shape)

        d_h_attn = alpha[:, :, None] * d_z_attn[:, None, :] + d_scores[:, :, None] * self.w_pool.T[None, :, :]
        d_h_mean = (mask[:, :, None] / counts[:, :, None]) * d_z_mean[:, None, :]
        return d_h_attn + d_h_mean


class SequenceTransformerEncoder:
    """
    Compact 2-Layer RoPE Transformer Sequence Encoder + Lexical Residual Projection
    with Orthogonal LoRA adapters. Captures word order and multi-scale phrasing while
    preserving high-dimensional subword lexical identity. Keeps VRAM << 50 MB on RTX 4090.
    """

    def __init__(
        self,
        backend,
        token_dim: int = 512,
        lex_dim: int = 1024,
        d_model: int = 64,
        num_heads: int = 4,
        ff_dim: int = 128,
        num_layers: int = 2,
        lora_rank: int = 8,
        lora_alpha: float = 12.0,
        max_len: int = 24,
        seed: int = 42,
    ):
        self.backend = backend
        self.xp = backend.xp
        self.token_dim = token_dim
        self.lex_dim = lex_dim
        self.d_model = d_model
        self.num_layers = num_layers

        self.in_proj = OrthogonalLoRALinear(backend, token_dim, d_model, rank=0, alpha=0.0, seed=seed)
        self.in_ln = LayerNorm(backend, d_model)
        self.blocks = [
            TransformerBlock(
                backend,
                d_model=d_model,
                num_heads=num_heads,
                ff_dim=ff_dim,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                max_len=max_len,
                seed=seed + 20 * (i + 1),
            )
            for i in range(num_layers)
        ]
        self.ln_out = LayerNorm(backend, d_model)
        self.pool = AttentionMeanPooling(backend, d_model, seed=seed + 100)
        self.lex_proj = OrthogonalLoRALinear(
            backend, lex_dim, d_model, rank=lora_rank, alpha=lora_alpha, seed=seed + 150
        )
        self.final_ln = LayerNorm(backend, d_model)
        self._cache = None

    def lora_layers(self):
        layers = [("lex_proj", self.lex_proj)]
        for idx, blk in enumerate(self.blocks):
            layers.append((f"b{idx}.attn.W_q", blk.attn.W_q))
            layers.append((f"b{idx}.attn.W_v", blk.attn.W_v))
            layers.append((f"b{idx}.ff1", blk.ff1))
            layers.append((f"b{idx}.ff2", blk.ff2))
        return layers

    def ensure_adapter(self, domain_id: str, seed: int = 0):
        for i, (_, layer) in enumerate(self.lora_layers()):
            layer.ensure_adapter(domain_id, seed=seed + i * 7)

    def lock_domain_subspace(self, domain_id: str, max_basis_ratio: float = 0.75):
        for _, layer in self.lora_layers():
            layer.lock_domain_subspace(domain_id, max_basis_ratio=max_basis_ratio)

    def named_shared_params(self):
        params = [
            ("in_proj.W", self.in_proj.W),
            ("in_proj.b", self.in_proj.b),
            ("in_ln.gamma", self.in_ln.gamma),
            ("in_ln.beta", self.in_ln.beta),
        ]
        for idx, blk in enumerate(self.blocks):
            params.extend([
                (f"b{idx}.ln1.gamma", blk.ln1.gamma),
                (f"b{idx}.ln1.beta", blk.ln1.beta),
                (f"b{idx}.attn.W_q.W", blk.attn.W_q.W),
                (f"b{idx}.attn.W_q.b", blk.attn.W_q.b),
                (f"b{idx}.attn.W_k.W", blk.attn.W_k.W),
                (f"b{idx}.attn.W_k.b", blk.attn.W_k.b),
                (f"b{idx}.attn.W_v.W", blk.attn.W_v.W),
                (f"b{idx}.attn.W_v.b", blk.attn.W_v.b),
                (f"b{idx}.attn.W_o.W", blk.attn.W_o.W),
                (f"b{idx}.attn.W_o.b", blk.attn.W_o.b),
                (f"b{idx}.ln2.gamma", blk.ln2.gamma),
                (f"b{idx}.ln2.beta", blk.ln2.beta),
                (f"b{idx}.ff1.W", blk.ff1.W),
                (f"b{idx}.ff1.b", blk.ff1.b),
                (f"b{idx}.ff2.W", blk.ff2.W),
                (f"b{idx}.ff2.b", blk.ff2.b),
            ])
        params.extend([
            ("ln_out.gamma", self.ln_out.gamma),
            ("ln_out.beta", self.ln_out.beta),
            ("pool.w_pool", self.pool.w_pool),
            ("lex_proj.W", self.lex_proj.W),
            ("lex_proj.b", self.lex_proj.b),
            ("final_ln.gamma", self.final_ln.gamma),
            ("final_ln.beta", self.final_ln.beta),
        ])
        return params

    def named_shared_grads(self):
        grads = [
            ("in_proj.W", self.in_proj.dW),
            ("in_proj.b", self.in_proj.db),
            ("in_ln.gamma", self.in_ln.dgamma),
            ("in_ln.beta", self.in_ln.dbeta),
        ]
        for idx, blk in enumerate(self.blocks):
            grads.extend([
                (f"b{idx}.ln1.gamma", blk.ln1.dgamma),
                (f"b{idx}.ln1.beta", blk.ln1.dbeta),
                (f"b{idx}.attn.W_q.W", blk.attn.W_q.dW),
                (f"b{idx}.attn.W_q.b", blk.attn.W_q.db),
                (f"b{idx}.attn.W_k.W", blk.attn.W_k.dW),
                (f"b{idx}.attn.W_k.b", blk.attn.W_k.db),
                (f"b{idx}.attn.W_v.W", blk.attn.W_v.dW),
                (f"b{idx}.attn.W_v.b", blk.attn.W_v.db),
                (f"b{idx}.attn.W_o.W", blk.attn.W_o.dW),
                (f"b{idx}.attn.W_o.b", blk.attn.W_o.db),
                (f"b{idx}.ln2.gamma", blk.ln2.dgamma),
                (f"b{idx}.ln2.beta", blk.ln2.dbeta),
                (f"b{idx}.ff1.W", blk.ff1.dW),
                (f"b{idx}.ff1.b", blk.ff1.db),
                (f"b{idx}.ff2.W", blk.ff2.dW),
                (f"b{idx}.ff2.b", blk.ff2.db),
            ])
        grads.extend([
            ("ln_out.gamma", self.ln_out.dgamma),
            ("ln_out.beta", self.ln_out.dbeta),
            ("pool.w_pool", self.pool.dw_pool),
            ("lex_proj.W", self.lex_proj.dW),
            ("lex_proj.b", self.lex_proj.db),
            ("final_ln.gamma", self.final_ln.dgamma),
            ("final_ln.beta", self.final_ln.dbeta),
        ])
        return grads

    def set_shared_param(self, name: str, new_val):
        parts = name.split(".")
        obj = self
        for p in parts[:-1]:
            if p.startswith("b") and p[1:].isdigit():
                obj = obj.blocks[int(p[1:])]
            else:
                obj = getattr(obj, p)
        setattr(obj, parts[-1], new_val)

    def forward(self, x_seq, mask, x_lex=None, domain_id: str = None, domain_weights: dict = None):
        h0 = self.in_ln.forward(self.in_proj.forward(x_seq)) * mask[:, :, None]
        h = h0
        for blk in self.blocks:
            h = blk.forward(h, mask, domain_id=domain_id, domain_weights=domain_weights)
        h_norm = self.ln_out.forward(h) * mask[:, :, None]
        z_pooled = self.pool.forward(h_norm, mask)

        counts = self.xp.maximum(self.xp.sum(mask, axis=1, keepdims=True), 1.0)
        z_skip = self.xp.sum(h0, axis=1) / counts
        z_seq = z_pooled + 0.35 * z_skip
        if x_lex is not None:
            z_lex = self.lex_proj.forward(x_lex, domain_id=domain_id, domain_weights=domain_weights)
            z_fused = 0.55 * z_seq + 0.65 * z_lex
            has_lex = True
        else:
            z_fused = z_seq
            has_lex = False
        z = self.final_ln.forward(z_fused)
        self._cache = (mask, counts, has_lex)
        return z

    def backward(self, d_z, train_base: bool = True, train_adapter: bool = True, project_grad: bool = True):
        mask, counts, has_lex = self._cache
        d_pre_final = self.final_ln.backward(d_z, train_params=train_base)
        if has_lex:
            d_z_seq = 0.55 * d_pre_final
            self.lex_proj.backward(
                0.65 * d_pre_final, train_base=train_base, train_adapter=train_adapter, project_grad=project_grad
            )
        else:
            d_z_seq = d_pre_final

        d_h_norm = self.pool.backward(d_z_seq, train_params=train_base) * mask[:, :, None]
        d_h = self.ln_out.backward(d_h_norm, train_params=train_base)

        for blk in reversed(self.blocks):
            d_h = blk.backward(
                d_h, train_base=train_base, train_adapter=train_adapter, project_grad=project_grad
            )

        d_h0_skip = (mask[:, :, None] / counts[:, :, None]) * (0.35 * d_z_seq[:, None, :])
        d_h0 = (d_h + d_h0_skip) * mask[:, :, None]
        d_proj = self.in_ln.backward(d_h0, train_params=train_base)
        return self.in_proj.backward(d_proj, train_base=train_base, train_adapter=False)


# ============================================================================
# 4. Bias-Free Cosine-Normalized Dynamic Head & AdamW Optimizer
# ============================================================================

class DynamicExpandingHead:
    """
    Cosine-Normalized Class-Incremental Output Head with Weight Imprinting:
        logits = scale * (x / ||x||_2) @ (W / ||W||_2)
    """

    def __init__(self, backend, in_dim: int, initial_classes: int = 0, scale: float = 12.0, cosine: bool = True, seed: int = 43):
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
        self._cache = None

    def expand_to(self, target_classes: int, imprinted_cols=None):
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
        if not self.cosine:
            self._cache = (x, None, None, None, None)
            return x @ self.W + self.b
        eps = 1e-8
        x_norm = self.xp.sqrt(self.xp.sum(x * x, axis=1, keepdims=True) + eps)
        w_norm = self.xp.sqrt(self.xp.sum(self.W * self.W, axis=0, keepdims=True) + eps)
        x_hat = x / x_norm
        w_hat = self.W / w_norm
        self._cache = (x, x_norm, w_norm, x_hat, w_hat)
        return self.scale * (x_hat @ w_hat)

    def backward(self, d_out):
        x, x_norm, w_norm, x_hat, w_hat = self._cache
        if not self.cosine:
            self.dW = x.T @ d_out
            self.db = self.xp.sum(d_out, axis=0, keepdims=True)
            return d_out @ self.W.T

        self.db = self.backend.zeros(self.b.shape)
        d_scaled = self.scale * d_out

        d_w_hat = x_hat.T @ d_scaled
        dot_w = self.xp.sum(d_w_hat * w_hat, axis=0, keepdims=True)
        self.dW = (d_w_hat - w_hat * dot_w) / w_norm

        d_x_hat = d_scaled @ w_hat.T
        dot_x = self.xp.sum(d_x_hat * x_hat, axis=1, keepdims=True)
        return (d_x_hat - x_hat * dot_x) / x_norm


class AdamWOptimizer:
    """GPU/CPU-transparent AdamW optimizer with dynamic shape alignment for expanding heads."""

    def __init__(self, backend, lr: float = 0.004, weight_decay: float = 1e-4, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.backend = backend
        self.xp = backend.xp
        self.lr = lr
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = {}

    def _align_state(self, state, target_shape):
        if state.shape == target_shape:
            return state
        new_state = self.backend.zeros(target_shape)
        r = min(state.shape[0], target_shape[0])
        c = min(state.shape[1], target_shape[1])
        new_state[:r, :c] = state[:r, :c]
        return new_state

    def step(self, name: str, param, grad, apply_wd: bool = True):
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
        update = m_hat / (self.xp.sqrt(v_hat) + self.eps)
        if apply_wd and self.weight_decay > 0.0 and param.ndim == 2 and not name.endswith(".b"):
            param = param * (1.0 - self.lr * self.weight_decay)
        return param - self.lr * update
