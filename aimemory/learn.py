"""Numpy models and the sign test, shared by what learns in aimemory.

Hand-written forward passes and backprop; no torch, no GPU. A forward pass is
one or two small matrix multiplies.

    LinearModel   logistic regression with L2
    MLPModel      one tanh hidden layer
    sign_test     the acceptance check every learned change must pass

The reranker (`rerank.py`) is the one learner on the read path today; it fits
a pairwise linear score with its own Newton solver and promotes it with
`sign_test`. The models here stay for anything that needs a pointwise
probability (the relevance gate is measured with one on the bench).
"""

import io
import math

import numpy as np

#: Layout of a serialized NeuralModel.
MODEL_FORMAT = 2


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def log_loss(p, y, w=None):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    losses = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    if w is None:
        return float(losses.mean()) if len(losses) else 0.0
    total = float(w.sum())
    return float((losses * w).sum() / total) if total > 0 else 0.0


class NeuralModel:
    """Shared training machinery. Subclasses define params and forward/backward."""

    stage = "neural"

    def __init__(self, n_in, mean=None, std=None):
        self.n_in = n_in
        self.mean = np.zeros(n_in, dtype=np.float32) if mean is None else mean
        self.std = np.ones(n_in, dtype=np.float32) if std is None else std

    def standardize(self, X):
        return (X - self.mean) / self.std

    def fit_scaling(self, X, w):
        total = float(w.sum()) or 1.0
        mean = (X * w[:, None]).sum(axis=0) / total
        var = ((X - mean) ** 2 * w[:, None]).sum(axis=0) / total
        self.mean = mean.astype(np.float32)
        self.std = np.sqrt(var + 1e-6).astype(np.float32)

    def predict(self, X):
        if len(X) == 0:
            return np.zeros(0)
        return sigmoid(self.forward(self.standardize(X))[0])

    def loss_and_grads(self, Xs, y, w, l2):
        """Weighted mean log-loss + L2, and its gradient for every param."""
        z, cache = self.forward(Xs)
        p = sigmoid(z)
        total = float(w.sum()) or 1.0
        # d(loss)/dz for weighted logistic loss.
        dz = (p - y) * w / total
        grads = self.backward(dz, cache)
        loss = log_loss(p, y, w)
        for i, param in enumerate(self.params()):
            if param.ndim > 1 or self.decays(i):
                loss += 0.5 * l2 * float((param ** 2).sum())
                grads[i] = grads[i] + l2 * param
        return loss, grads

    def decays(self, index):
        return False

    def fit(self, X, y, w, epochs=60, lr=0.01, l2=1e-3, batch=256, rng=None):
        """Adam over shuffled mini-batches. Scaling is fitted on X first."""
        rng = rng or np.random.default_rng(0)
        self.fit_scaling(X, w)
        Xs = self.standardize(X)
        params = self.params()
        m1 = [np.zeros_like(p) for p in params]
        m2 = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        n = len(Xs)
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                _, grads = self.loss_and_grads(Xs[idx], y[idx], w[idx], l2)
                step += 1
                for i, (param, grad) in enumerate(zip(params, grads)):
                    m1[i] = beta1 * m1[i] + (1 - beta1) * grad
                    m2[i] = beta2 * m2[i] + (1 - beta2) * grad * grad
                    m1h = m1[i] / (1 - beta1 ** step)
                    m2h = m2[i] / (1 - beta2 ** step)
                    param -= lr * m1h / (np.sqrt(m2h) + eps)

    # -- serialisation -------------------------------------------------------

    def to_bytes(self):
        buffer = io.BytesIO()
        arrays = {f"p{i}": p for i, p in enumerate(self.params())}
        np.savez(buffer, stage=np.array(self.stage), n_in=np.array(self.n_in),
                 model_format=np.array(MODEL_FORMAT), mean=self.mean, std=self.std, **arrays)
        return buffer.getvalue()

    @staticmethod
    def from_bytes(blob):
        data = np.load(io.BytesIO(blob), allow_pickle=False)
        stage = str(data["stage"])
        n_in = int(data["n_in"])
        cls = {"linear": LinearModel, "mlp": MLPModel}[stage]
        model = cls.empty(n_in, data)
        model.mean = data["mean"]
        model.std = data["std"]
        for i, param in enumerate(model.params()):
            param[...] = data[f"p{i}"]
        return model


class LinearModel(NeuralModel):
    stage = "linear"

    def __init__(self, n_in, mean=None, std=None):
        super().__init__(n_in, mean, std)
        self.w = np.zeros(n_in, dtype=np.float64)
        self.b = np.zeros(1, dtype=np.float64)

    @classmethod
    def empty(cls, n_in, data=None):
        return cls(n_in)

    def params(self):
        return [self.w, self.b]

    def decays(self, index):
        return index == 0

    def forward(self, Xs):
        return Xs @ self.w + self.b[0], Xs

    def backward(self, dz, Xs):
        return [Xs.T @ dz, np.array([dz.sum()])]


class MLPModel(NeuralModel):
    stage = "mlp"

    def __init__(self, n_in, hidden=64, mean=None, std=None, rng=None):
        super().__init__(n_in, mean, std)
        rng = rng or np.random.default_rng(0)
        scale = math.sqrt(1.0 / max(1, n_in))
        self.hidden = hidden
        self.W1 = rng.normal(0.0, scale, size=(n_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0.0, math.sqrt(1.0 / hidden), size=hidden)
        self.b2 = np.zeros(1)

    @classmethod
    def empty(cls, n_in, data=None):
        hidden = int(data["p1"].shape[0]) if data is not None else 64
        return cls(n_in, hidden=hidden)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def decays(self, index):
        return index in (0, 2)

    def forward(self, Xs):
        a1 = Xs @ self.W1 + self.b1
        h = np.tanh(a1)
        z = h @ self.W2 + self.b2[0]
        return z, (Xs, h)

    def backward(self, dz, cache):
        Xs, h = cache
        gW2 = h.T @ dz
        gb2 = np.array([dz.sum()])
        dh = np.outer(dz, self.W2)
        da1 = dh * (1.0 - h * h)
        gW1 = Xs.T @ da1
        gb1 = da1.sum(axis=0)
        return [gW1, gb1, gW2, gb2]


def sign_test(fixed, broken):
    """fixed - broken >= 2*sqrt(fixed + broken), and at least one fixed.

    `fixed` counts cases the new thing gets right that the old got wrong,
    `broken` the reverse. Two standard deviations of a fair coin over the
    discordant cases: a change that only reshuffles noise does not pass."""
    return fixed > 0 and (fixed - broken) >= 2.0 * math.sqrt(fixed + broken)


__all__ = ["sigmoid", "log_loss", "NeuralModel", "LinearModel", "MLPModel", "sign_test"]
