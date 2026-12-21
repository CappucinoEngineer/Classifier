"""Fit a shared logistic scorer on CLINC, then calibrate on disjoint intents."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from encoder import Encoder, ROOT, np
from scoring import Index
from scipy.optimize import minimize
from scipy.special import expit
from collections import defaultdict
import json


def fit(x, y, penalty, bounds=None):
    def objective(beta):
        z = x @ beta[:-1] + beta[-1]
        error = expit(z) - y
        loss = (np.logaddexp(0, z) - y*z).sum() + penalty * (beta[:-1]**2).sum()/2
        return loss, np.r_[x.T @ error + penalty*beta[:-1], error.sum()]
    result = minimize(objective, np.zeros(x.shape[1]+1), jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 500, "ftol":1e-10})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def coverage_cutoff(scores, known):
    """Minimize balanced error over validation requests, keeping ties together."""
    order = np.argsort(scores, kind="stable")
    scores, known = scores[order], known[order]
    scores, ends = np.unique(scores, return_index=True)
    ends = np.r_[ends[1:] - 1, len(known) - 1]
    missed_known = np.cumsum(known)[ends] / known.sum()
    accepted_oos = 1 - np.cumsum(~known)[ends] / (~known).sum()
    errors = missed_known + accepted_oos
    # An always-match baseline has 100% OOS error and zero missed known requests.
    if errors.min() > 1:
        return 0.0
    return float(scores[np.flatnonzero(errors == errors.min())[-1]])


def build(model):
    data = json.loads((ROOT/"data/clinc.json").read_text())
    groups = defaultdict(list)
    for text, label in data["train"]:
        groups[label].append(text)
    # Never consume the last 25 topics or the official test examples here.
    names = list(groups)[:125]
    encoder = Encoder(model)
    cache = {}
    def vector(s):
        if s not in cache:
            cache[s] = encoder.vector(encoder.tokens(s))
        return cache[s]

    def encode(items):
        if not items:
            return np.empty((0, encoder.dim), dtype=np.float32)
        return np.stack([vector(s) for s in items])
    train_x, train_y, val_x, val_y, val_known = [], [], [], [], []
    for offset in range(0, 125, 25):
        labels = names[offset:offset+25]
        is_val = offset == 100
        xs, ys = (val_x, val_y) if is_val else (train_x, train_y)
        outside = data["oos_val" if is_val else "oos_train"]
        prototypes = np.stack([encode(groups[label][:4]).mean(axis=0) for label in labels])
        prototypes /= np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-9)
        similarity = prototypes @ prototypes.T
        np.fill_diagonal(similarity, -np.inf)
        neighbors = np.argsort(-similarity, axis=1, kind="stable")
        for rep, count in enumerate([0, 2, 5, 9]):
            config = []
            for i, label in enumerate(labels):
                examples = groups[label]
                # Use confusable neighboring intents as exclusions. Each example
                # is drawn from configuration rows, disjoint from scored prompts.
                neg = [groups[labels[j]][rep] for j in neighbors[i, :rep - 1]] if rep >= 2 else []
                config.append(dict(name=label.replace("_", " "), description=examples[rep],
                                   examples=dict(positive=examples[4:4+count], negative=neg)))
            idx = Index(config, encode)
            prompts = [(s, i) for i, label in enumerate(labels)
                       for s in groups[label][14+rep:94:4]]
            prompts += [(s, -1) for s, _ in outside]
            for text, label in prompts:
                x = idx.features(text, vector(text))
                xs.append(x)
                ys.append(np.arange(len(labels)) == label)
                if is_val:
                    val_known.append(label >= 0)
        print(model,offset+25,"intents", flush=True)
    x, y = np.vstack(train_x), np.concatenate(train_y)
    bounds = [(None, None)] * (x.shape[1] + 1)
    bounds[11:13] = [(None, 0)] * 2
    beta = fit(x, y, 2.0, bounds=bounds)
    vx, vy = np.vstack(val_x), np.concatenate(val_y)
    a, b = fit((vx @ beta[:-1] + beta[-1])[:, None], vy, 0.01,
               bounds=[(0, None), (None, None)])
    beta *= a
    beta[-1] += b
    p = expit(vx @ beta[:-1]+beta[-1])
    print("Validation Brier score",np.mean((p-vy)**2))
    score_max = p.reshape(len(val_known), -1).max(axis=1)
    coverage = coverage_cutoff(score_max, np.asarray(val_known))
    params = dict(coef=beta[:-1].tolist(), intercept=beta[-1], coverage_cutoff=coverage, dataset="CLINC150",
                  fit_intents=names[:100], calibration_intents=names[100:])
    (ROOT/"training"/f"{model}.json").write_text(json.dumps(params, indent=2)+"\n")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["potion","minilm"]:
        if name == "minilm":
            from training.fit_competition import build as fit_minilm
            fit_minilm(ROOT / "training")
        else:
            build(name)
