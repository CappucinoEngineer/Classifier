"""Fit a two-stage MiniLM scorer using CLINC training prompts only.

Run from the repository root with python3 -m training.fit_competition.
The final 25 development intents and OOS validation prompts only produce metrics.
"""
from collections import defaultdict
import json
from pathlib import Path
import argparse

from encoder import Encoder, ROOT, normalized, np
from scoring import Index, competition_features
from training.fit import coverage_cutoff, fit
from scipy.special import expit


def collect(groups, names, outside, encode):
    features, targets = [], []
    for offset in range(0, len(names), 25):
        block = names[offset:offset + 25]
        for rep, count in enumerate((0, 2, 5, 9)):
            # Hold out a rotating group of in-domain intents as near negatives.
            start = 5 * rep
            labels = block[:start] + block[start + 5:]
            config = []
            seeds = np.stack([encode(groups[label][:4]).mean(axis=0) for label in labels])
            related = normalized(seeds) @ normalized(seeds).T
            np.fill_diagonal(related, -np.inf)
            for i, label in enumerate(labels):
                examples = groups[label]
                neighbors = np.argsort(-related[i])[:max(0, rep - 1)]
                negatives = [groups[labels[j]][rep] for j in neighbors]
                config.append(dict(name=label.replace("_", " "), description=examples[rep],
                                   examples=dict(positive=examples[4:4 + count], negative=negatives)))
            idx = Index(config, encode)
            prompts = [(s, label) for label in block for s in groups[label][14+rep:94:4]]
            prompts.extend((s, None) for s, _ in outside)
            for text, label in prompts:
                features.append(idx.features(text, encode([text])[0]))
                targets.append([other == label for other in labels])
    return np.stack(features), np.array(targets)


def score(beta, x):
    return x @ beta[:-1] + beta[-1]


def metrics(p, y, coverage):
    accepted = p > .95
    known = y.any(axis=1)
    covered = p.max(axis=1) > coverage
    return dict(precision=(accepted & y).sum()/max(accepted.sum(), 1),
                recall=(accepted & y).sum()/y.sum(),
                unrelated=accepted[~known].any(axis=1).mean(),
                missed_unknown=covered[~known].mean(), missed_known=1-covered[known].mean())


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    data = json.loads((ROOT / "data/clinc.json").read_text())
    groups = defaultdict(list)
    for text, label in data["train"]:
        groups[label].append(text)
    names = list(groups)[:125]
    encoder = Encoder("minilm")
    cache = {}
    def raw(items):
        for s in items:
            if s not in cache:
                cache[s] = encoder.vector(encoder.tokens(s))
        return np.stack([cache[s] for s in items]) if items else np.empty((0, encoder.dim))

    residuals = []
    for label in names[:75]:
        sample = raw(groups[label][:60])
        residuals.extend(sample - sample.mean(axis=0))
    residuals = np.stack(residuals)
    variances, directions = np.linalg.eigh(residuals.T @ residuals / len(residuals))
    # Shrink towards isotropy to avoid amplifying poorly estimated directions.
    scale = (variances + variances.mean()) ** -.5
    transform = (directions * scale) @ directions.T
    np.save(output / "minilm-whitening.npy", transform)
    def encode(items):
        return normalized(raw(items) @ transform)

    def split(start, end, outside):
        print("Collecting", start, end, flush=True)
        return collect(groups, names[start:end], outside, encode)

    x, y = split(0, 75, data["oos_train"][:75])
    first = fit(x.reshape(-1, 16), y.ravel(), 2., bounds=[(None, None)] * 11 + [(None, 0)] * 2 + [(None, None)] * 4)
    cx, cy = split(75, 100, data["oos_train"][75:])
    stage = competition_features(score(first, cx))
    second = fit(stage.reshape(-1, stage.shape[-1]), cy.ravel(), 2.,
                 bounds=[(0,None), (0,None), (None,None)])
    calibrated = expit(score(second, stage))
    cutoff = coverage_cutoff(calibrated.max(axis=1), cy.any(axis=1))
    dx, dy = split(100, 125, data["oos_val"])
    predictions = expit(score(second, competition_features(score(first, dx))))
    print("Development", metrics(predictions, dy, cutoff), flush=True)
    params = dict(whiten=True, coef=first[:-1].tolist(), intercept=first[-1], competition=second.tolist(),
                  coverage_cutoff=cutoff, dataset="CLINC150", fit_intents=names[:75],
                  calibration_intents=names[75:100])
    (output / "minilm-competition.json").write_text(json.dumps(params, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / ".work")
    output = parser.parse_args().output_dir
    build(output)
