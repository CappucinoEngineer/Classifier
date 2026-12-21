"""Fit one ordered-pair model from hand-authored, non-benchmark topics.

Run at the repository root with python3 -m training.relations_fit. Copy the
printed coefficients into relations.py when deliberately updating the model.
Neither the training corpus nor SciPy is required for production inference.
"""
import json
from itertools import permutations
from pathlib import Path

from encoder import Encoder
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from relations import _Definition, _features


def dataset(encode):
    groups = json.loads(Path(__file__).with_name("relations_data.json").read_text())
    for group in groups:
        topics = [group["parent"], *group["children"], *group["peers"]]
        vectors = encode([title + ". " + desc for title, desc in topics])
        defs = [_Definition(dict(name=n, description=d)) for n, d in topics]
        for i, j in permutations(range(len(defs)), 2):
            target = j == 0 and i <= len(group["children"])
            yield _features(defs[i], defs[j], float(vectors[i] @ vectors[j])), target


def fit():
    rows = []
    for model in ("potion", "minilm"):
        rows.extend(dataset(Encoder(model).encode))
    x, y = (np.asarray(a, dtype=float) for a in zip(*rows))
    weights = np.where(y, 2., 1.)

    def objective(coef):
        logits = x @ coef
        loss = np.logaddexp(0., logits) - y * logits
        penalty = np.r_[0., coef[1:]] * .5
        return (loss @ weights + .5 * penalty @ coef,
                x.T @ ((expit(logits) - y) * weights) + penalty)
    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    print("_COEF =", tuple(result.x.round(5).tolist()))


if __name__ == "__main__":
    fit()
