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


def fit(x, y, penalty):
    def objective(beta):
        z = x @ beta[:-1] + beta[-1]
        error = expit(z) - y
        loss = (np.logaddexp(0, z) - y*z).sum() + penalty * (beta[:-1]**2).sum()/2
        return loss, np.r_[x.T @ error + penalty*beta[:-1], error.sum()]
    result = minimize(objective, np.zeros(x.shape[1]+1), jac=True, method="L-BFGS-B",
                      options={"maxiter": 500, "ftol":1e-10})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def build(model):
    data = json.loads((ROOT/"data/clinc.json").read_text())
    groups = defaultdict(list)
    for text, label in data["train"]:
        groups[label].append(text)
    # Never consume the last 25 topics or the official test examples here.
    names = list(groups)[:125]
    encoder = Encoder(model)
    rng = np.random.default_rng(21)
    cache = {}
    def vector(s):
        if s not in cache:
            cache[s] = encoder.vector(encoder.tokens(s))
        return cache[s]

    def encode(items):
        if not items:
            return np.empty((0, encoder.dim), dtype=np.float32)
        return np.stack([vector(s) for s in items])
    train_x, train_y, val_x, val_y = [], [], [], []
    for offset in range(0, 125, 25):
        labels = names[offset:offset+25]
        is_val = offset == 100
        xs, ys = (val_x, val_y) if is_val else (train_x, train_y)
        outside = data["oos_val" if is_val else "oos_train"]
        for rep, count in enumerate([0, 2, 5, 9]):
            config = []
            for label in labels:
                examples = groups[label]
                # Rotate independent configuration examples; other labels supply exclusions.
                neg = [groups[rng.choice([k for k in labels if k != label])][0]] if rep >= 2 else []
                config.append(dict(name=label.replace("_", " "), description=examples[rep],
                                   examples=dict(positive=examples[4:4+count], negative=neg)))
            idx = Index(config, encode)
            prompts = [(s, i) for i, label in enumerate(labels)
                       for s in groups[label][14+rep:94:4]]
            prompts += [(s, -1) for s, _ in outside]
            for text, label in prompts:
                x = idx.features(text, vector(text))
                # Subsample distant negatives but keep all plausible competitors.
                best = np.argsort(x[:, 2])[-6:]
                if label >= 0:
                    best = np.union1d(best,[label])
                xs.append(x[best])
                ys.append((best == label).astype(float))
        print(model,offset+25,"intents", flush=True)
    x, y = np.vstack(train_x), np.concatenate(train_y)
    beta = fit(x,y,2.0)
    # Exclusions are optional. Never increase the score because of a negative example.
    beta[11:13] = np.minimum(beta[11:13],[-4.0,-6.0])
    vx, vy = np.vstack(val_x), np.concatenate(val_y)
    a,b = fit((vx @ beta[:-1] + beta[-1])[:,None],vy,0.01)
    beta *= a
    beta[-1] += b
    p = expit(vx @ beta[:-1]+beta[-1])
    print("Validation Brier score",np.mean((p-vy)**2))
    params = dict(coef=beta[:-1].tolist(), intercept=beta[-1], dataset="CLINC150",
                  fit_intents=names[:100], calibration_intents=names[100:])
    (ROOT/"training"/f"{model}.json").write_text(json.dumps(params, indent=2)+"\n")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["potion","minilm"]:
        build(name)
