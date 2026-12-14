"""Online Elastic Weight Consolidation (EWC) supporting GPU/CPU and dynamic head expansion."""
import numpy as np


class OnlineEWCRegularizer:
    """
    Computes empirical diagonal Fisher Information Matrix over shared weights
    and applies quadratic protection:
        L_ewc = (lambda_ewc / 2) * sum_i F_i * (theta_i - theta*_i)^2
    Automatically pads Fisher/anchor tensors when the dynamic output head grows.
    """

    def __init__(self, backend, lambda_ewc: float = 35.0, gamma: float = 0.85):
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
        r = min(arr.shape[0], target_shape[0])
        c = min(arr.shape[1], target_shape[1])
        out[:r, :c] = arr[:r, :c]
        return out

    def consolidate(self, model, X, y, domain_id: str = None):
        n = X.shape[0]
        if n == 0:
            return
        new_fisher = {name: self.backend.zeros(param.shape) for name, param in model.named_shared_params()}

        for i in range(n):
            xi = X[i : i + 1]
            yi = y[i : i + 1]
            model.forward_and_backward_single(xi, yi, domain_id=domain_id)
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