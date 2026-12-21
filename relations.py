"""Conservative automatic topic inclusion, evaluated only on configuration load.

The learned score ranks ordered definition pairs. It is not the per-prompt
confidence. We require lexical support and a clear direction before linking
topics. Uncertain pairs stay independent, so neither can suppress the other.
"""
import re
from itertools import combinations

import numpy as np

from scoring import words


# See training/relations_fit.py. First coefficient is the intercept.
_COEF = (-3.58588, 2.63327, 5.07736, -1.85429, 3.35882, 1.91615, -0.58956,
         -1.24667, -0.3471, 1.04078, -1.09097, 0.04263, -0.88687, 2.06902,
         -0.79603, 1.95834)
_LIST = re.compile(r",|;|\b(?:and|or|including|includes|such as)\b", re.I)


class _Definition:
    def __init__(self, topic):
        self.title = topic["name"].strip().lower()
        self.name = words(topic["name"])
        desc = topic["description"]
        self.desc = words(desc)
        self.breadth = min(len(_LIST.findall(desc)), 2)
        examples = topic.get("examples", {})
        self.positive = [words(e) for e in examples.get("positive", ())]
        self.negative = [words(e) for e in examples.get("negative", ())]


def _features(child, parent, similarity):
    c, p = child.name, parent.name
    return [
        1.0, similarity, float(p < c), float(c < p),
        float(p <= child.desc), float(c <= parent.desc),
        len(c & parent.desc) / max(len(c), 1),
        len(p & child.desc) / max(len(p), 1),
        len(c & p) / max(len(c | p), 1),
        parent.breadth, child.breadth,
        min(len(c), 4), min(len(p), 4),
        float(child.title.endswith(" " + parent.title)),
        float(bool(((c | child.desc) - p) & parent.desc)),
        float(bool(((p | parent.desc) - c) & child.desc)),
    ]


def _unsupported(child, parent):
    # A negative example naming the child is evidence against inclusion.
    return any(child.name <= ex or ex in child.positive
               for ex in parent.negative if ex)


def _ancestors(edges):
    """Return the closure after removing all links within cycles."""
    def closure(graph):
        reachable = [row.copy() for row in graph]
        for k, parents in enumerate(reachable):
            for row in reachable:
                if k in row:
                    row.update(parents)
        return reachable

    reachable = closure(edges)
    if not any(i in row for i, row in enumerate(reachable)):
        return reachable
    return closure([{j for j in row if i not in reachable[j]}
                    for i, row in enumerate(edges)])


def infer_parents(topics, encode):
    """Infer all ancestors of each topic, as sets of positions in topics."""
    edges = [set() for _ in topics]
    if len(topics) < 2:
        return edges
    defs = [_Definition(t) for t in topics]
    vectors = encode([t["name"] + ". " + t["description"] for t in topics])
    similarities = vectors @ vectors.T
    for i, j in combinations(range(len(topics)), 2):
        a, b = defs[i], defs[j]
        if not a.name or not b.name or a.name == b.name:
            continue
        similarity = float(similarities[i, j])
        for ci, pi in ((i, j), (j, i)):
            child, parent = defs[ci], defs[pi]
            if _unsupported(child, parent):
                continue
            if not (parent.name < child.name or parent.name <= child.desc
                    or child.name <= parent.desc or any(
                        child.name <= e for e in parent.positive)):
                continue
            score = np.dot(_COEF, _features(child, parent, similarity))
            reverse = np.dot(_COEF, _features(parent, child, similarity))
            if score > 1 and reverse < 0:
                edges[ci].add(pi)
    # A transitive path can otherwise reintroduce a directly excluded link.
    return [{j for j in row if not _unsupported(defs[i], defs[j])}
            for i, row in enumerate(_ancestors(edges))]
