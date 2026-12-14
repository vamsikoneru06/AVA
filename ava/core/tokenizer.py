"""Pure-Python dynamic signed feature-hashing vectorizer (zero fixed vocab)."""
import re
import hashlib
import numpy as np


class HashingTextVectorizer:
    """
    Maps arbitrary user text (including brand-new personal slang and typos)
    into a fixed-dim L2-normalized vector using word unigrams, word bigrams,
    and character 3-grams via signed MD5 hashing.
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _hash_token(self, token: str):
        h = hashlib.md5(token.encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "little") % self.dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        return idx, sign

    def encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        cleaned = re.sub(r"[^a-z0-9\s'_\-]", " ", text.lower()).strip()
        words = cleaned.split()
        if not words:
            return vec

        tokens = []
        for w in words:
            tokens.append((f"w:{w}", 2.0))
        for i in range(len(words) - 1):
            tokens.append((f"b:{words[i]}_{words[i+1]}", 1.5))
        for w in words:
            padded = f"<{w}>"
            for i in range(len(padded) - 2):
                tokens.append((f"c:{padded[i:i+3]}", 0.45))

        for tok, weight in tokens:
            idx, sign = self._hash_token(tok)
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def encode_batch(self, texts) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.encode_one(t) for t in texts])