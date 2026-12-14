"""Dynamically Expandable Hebbian Fast-Weight Associative Memory."""
import numpy as np


class DynamicHebbianFastWeights:
    """
    Wake-mode instant one-shot memory:
        M_t = decay * M_{t-1} + eta * outer(k_t, v_t)
    Expands columns automatically whenever the user registers a brand-new intent.
    """

    def __init__(self, backend, key_dim: int, num_classes: int = 0, decay: float = 0.985, eta: float = 3.0):
        self.backend = backend
        self.xp = backend.xp
        self.key_dim = key_dim
        self.num_classes = num_classes
        self.decay = decay
        self.eta = eta
        self.M = backend.zeros((key_dim, num_classes))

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

    def query(self, keys):
        if self.num_classes == 0:
            return self.backend.zeros((keys.shape[0], 0))
        norms = self.xp.linalg.norm(keys, axis=1, keepdims=True) + 1e-8
        k_norm = keys / norms
        return k_norm @ self.M

    def reset(self):
        self.M = self.backend.zeros((self.key_dim, self.num_classes))