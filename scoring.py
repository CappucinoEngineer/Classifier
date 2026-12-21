"""Topic-independent match features shared by offline calibration and the CLI."""
import json
import os
import re
from encoder import ROOT, normalized, np

STOP = set("""i a an the please would could do does can should is are was were be been
how why when which what what's who from about with that this you your my to for of at in
by and or as me on it someone tell show explain help like want need get make give some
has have had will there any if just know am more other we us our people things into
new where long much many did so if them their using use provide information questions
requests related examples""".split())


def words(s):
    result = set()
    for w in re.findall("[a-z0-9]+", s.lower()):
        if w in STOP or len(w) < 2:
            continue
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        result.add(w)
    return result


def overlap(tokens, other):
    return len(tokens & other) / max(1, len(tokens | other))


def features_for(texts, encode):
    return encode(texts), [words(t) for t in texts]


class Index:
    def __init__(self, topics, encode):
        self.topics = topics
        names = [t["name"] for t in topics]
        descs = [t["description"] for t in topics]
        self.name_vec, self.names = features_for(names, encode)
        self.desc_vec, self.descs = features_for(descs, encode)
        self.examples = []
        self.negative = []
        self.support = []
        self.centers = []
        for i, topic in enumerate(topics):
            ex = topic.get("examples", {})
            pos, pos_words = features_for(ex.get("positive", []), encode)
            neg, neg_words = features_for(ex.get("negative", []), encode)
            self.examples.append((pos, pos_words))
            self.negative.append((neg, neg_words))
            self.support.append(self.names[i] | self.descs[i] | set().union(*pos_words))
            center = self.name_vec[i] + self.desc_vec[i]
            if len(pos):
                center += 2 * normalized(pos.mean(axis=0))
            self.centers.append(normalized(center))
        self.centers = np.stack(self.centers)

    def features(self, text, vec):
        tokens = words(text)
        n = len(self.names)
        out = np.zeros((n, 16), dtype=np.float64)
        out[:, 0] = self.name_vec @ vec
        out[:, 1] = self.desc_vec @ vec
        out[:, 2] = self.centers @ vec
        for i in range(n):
            row = out[i]
            name, desc = self.names[i], self.descs[i]
            row[3] = len(name & tokens) / max(1, len(name))
            row[4] = overlap(desc, tokens)
            row[5] = len(tokens & self.support[i]) / max(1, len(tokens))
            row[6] = bool(name and name <= tokens)
            pos, lex = self.examples[i]
            if len(pos):
                sim = pos @ vec
                row[7] = sim.max()
                row[8] = sim.mean()
                row[9] = max(overlap(tokens, w) for w in lex)
                row[10] = 1
            neg, neg_lex = self.negative[i]
            if len(neg):
                match_cosine = max(row[0], row[1], row[2], row[7])
                match_overlap = max(overlap(tokens, name), row[4], row[9])
                row[11] = max(0, float((neg @ vec).max()) - match_cosine)
                row[12] = max(0, max(overlap(tokens, w) for w in neg_lex) - match_overlap)
        # A weak nearest neighbour should not win merely because it is first.
        # Limit the effect of competition when two topics both fit.
        signal = np.maximum(out[:, 2], out[:, 7]) + 0.18*out[:, 3]
        second = np.partition(signal, -2)[-2] if n > 1 else 0.35
        competing = np.full(n, signal.max())
        competing[signal.argmax()] = second
        out[:, 13] = np.clip(signal - competing, -0.35, 0.18)
        out[:, 14] = np.maximum(out[:, 0], out[:, 1])
        out[:, 15] = np.log1p(len(tokens))
        return out


def competition_features(logits):
    """Pairwise evidence plus its lead over the strongest alternative."""
    if logits.shape[-1] == 1:
        margin = np.zeros_like(logits)
    else:
        ranked = np.partition(logits, -2, axis=-1)
        strongest = ranked[..., -1:]
        rival = np.where(logits == strongest, ranked[..., -2:-1], strongest)
        margin = np.clip(logits - rival, -10., 10.)
    return np.stack([logits, margin], axis=-1)


class Scorer:
    def __init__(self, encoder, topics):
        self.encoder = encoder
        name = encoder.model
        if name == "minilm":
            profile = os.environ.get("MINILM_SCORER", "baseline")
            if profile == "competition":
                name = "minilm-competition"
            elif profile != "baseline":
                raise ValueError("MINILM_SCORER must be baseline or competition")
        params = json.loads((ROOT / "training" / f"{name}.json").read_text())
        self.transform = None
        if params.get("whiten"):
            self.transform = np.load(ROOT / "training" / f"{encoder.model}-whitening.npy")
        self.index = Index(topics, lambda items: self.project(encoder.encode(items)))
        self.coef = np.asarray(params["coef"])
        self.intercept = params["intercept"]
        self.competition = params.get("competition")
        self.coverage_cutoff = params["coverage_cutoff"]

    def project(self, vectors):
        if self.transform is None:
            return vectors
        return normalized(vectors @ self.transform)

    def predict(self, text, ids):
        return self.score_vector(text, self.encoder.vector(ids))

    def score_vector(self, text, vector):
        x = self.index.features(text, self.project(vector))
        logits = x @ self.coef + self.intercept
        if self.competition is not None:
            logits = competition_features(logits) @ self.competition[:-1] + self.competition[-1]
        return 1 / (1 + np.exp(-np.clip(logits, -35, 35)))
