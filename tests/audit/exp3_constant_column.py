"""A feature constant in training (std -> 1e-3) that takes another value later."""
import sys
sys.path.insert(0, "/src/aimemory")
import numpy as np
from aimemory.learn import LinearModel, MLPModel, SCALAR_NAMES, N_SCALARS

rng = np.random.default_rng(0)
n = 400
X = rng.normal(size=(n, N_SCALARS)).astype(np.float32)
CON = SCALAR_NAMES.index("contradictions")
AU = SCALAR_NAMES.index("attr_user"); AO = SCALAR_NAMES.index("attr_observed")
X[:, CON] = 0.0; X[:, AU] = 1.0; X[:, AO] = 0.0
y = (X[:, 0] > 0).astype(float)          # signal in column 0 only
w = np.ones(n)
probe = X[:5].copy()
odd = probe.copy(); odd[:, CON] = 0.2; odd[:, AU] = 0.0; odd[:, AO] = 1.0

for cls in (LinearModel, MLPModel):
    model = cls(N_SCALARS) if cls is LinearModel else cls(N_SCALARS, hidden=16)
    model.fit(X, y, w, epochs=60)
    print(cls.__name__, "std of const cols:", model.std[[CON, AU, AO]])
    print("  normal rows p:", np.round(model.predict(probe), 3), "labels", y[:5])
    print("  same rows, contradiction=1 & attribution=observed p:",
          np.round(model.predict(odd), 3))
    # one online step (as Scorer.learn does) with one such row + 32 replay rows
    batch = np.vstack([odd[:1], X[5:37]]); yb = np.concatenate([[0.0], y[5:37]])
    model.sgd_step(batch, yb, np.ones(len(batch)), lr=0.05, l2=1e-3)
    print("  after ONE sgd step incl. that row; odd rows p:", np.round(model.predict(odd), 3),
          " normal rows p:", np.round(model.predict(probe), 3))
