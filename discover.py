"""Suggest new topics from unmatched English prompts in a local JSONL file."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

from encoder import Encoder, ROOT, normalized, np
from scoring import Scorer, words
from topic_cli import load_config, nonempty, requests_in


@dataclass
class Prompt:
    text: str
    line: int
    vector: np.ndarray
    occurrences: int = 1


def unmatched_prompts(stream, encoder, topics, limit, cutoff):
    scorer = Scorer(encoder, topics)
    prompts = {}
    counts = dict(input_records=0, invalid_records=0, oversized_records=0,
                  matched_records=0, unmatched_records=0)
    for number, line in enumerate(stream, 1):
        counts["input_records"] += 1
        try:
            record = json.loads(line)
            if not isinstance(record, dict) or not nonempty(record.get("text")):
                raise ValueError("Missing prompt")
            prompt = record["text"]
            prompt.encode("utf-8")
        except (ValueError, RecursionError):
            counts["invalid_records"] += 1
            continue
        ids = encoder.tokens(prompt)
        if len(ids) > limit:
            counts["oversized_records"] += 1
            continue
        vector = encoder.vector(ids)
        parts = requests_in(prompt)
        scores = (scorer.score_vector(prompt, vector),) if parts == [prompt] else (
            scorer.predict(part, encoder.tokens(part)) for part in parts
        )
        # Parent suppression can remove broader labels but preserves a
        # qualifying leaf, so coverage only requires the existence of a match.
        if any(np.any(row > cutoff) for row in scores):
            counts["matched_records"] += 1
            continue
        counts["unmatched_records"] += 1
        key = " ".join(prompt.casefold().split())
        if key in prompts:
            prompts[key].occurrences += 1
        else:
            prompts[key] = Prompt(prompt, number, vector)
    counts["unique_unmatched"] = len(prompts)
    return list(prompts.values()), counts


def cluster(prompts, similarity):
    if not prompts:
        return []
    # Greedy cosine clustering in file order. Each distinct prompt contributes
    # once to the centroid, so repeated records don't steer the groups.
    sums = np.empty((len(prompts), prompts[0].vector.size), dtype=np.float32)
    centers = np.empty_like(sums)
    groups = []
    for prompt in prompts:
        sims = centers[:len(groups)] @ prompt.vector
        best = int(sims.argmax()) if len(sims) else 0
        if not len(sims) or sims[best] < similarity:
            best = len(groups)
            groups.append([])
            sums[best] = 0
        groups[best].append(prompt)
        sums[best] += prompt.vector
        centers[best] = normalized(sums[best])
    return [(group, centers[i]) for i, group in enumerate(groups)]


def suggested_name(group, representative):
    phrases = Counter()
    keywords = Counter()
    for prompt in group:
        tokens = re.findall(r"[a-z0-9]+", prompt.text.lower())
        meaningful = [bool(words(token)) for token in tokens]
        keywords.update({token for token, keep in zip(tokens, meaningful) if keep})
        phrases.update({
            " ".join(tokens[i:i+2]) for i in range(len(tokens)-1)
            if all(meaningful[i:i+2])
        })
    recurring = [phrase for phrase, count in phrases.items() if count >= 2]
    if recurring:
        return min(recurring, key=lambda phrase: (-phrases[phrase], phrase)).capitalize()
    if keywords:
        ranked = sorted(keywords, key=lambda token: (-keywords[token], token))
        repeated = [token for token in ranked if keywords[token] >= 2]
        if repeated:
            return " ".join(repeated[:3]).capitalize()
    return " ".join(representative.split())[:72]


def discover(stream, encoder, config, similarity, min_size):
    topics, limit, _, cutoff, _ = config
    if cutoff is None:
        raise ValueError("Discovery requires a numeric confidence threshold")
    prompts, counts = unmatched_prompts(stream, encoder, topics, limit, cutoff)
    groups = sorted(cluster(prompts, similarity), key=lambda item: -len(item[0]))
    names = {topic["name"].strip().casefold() for topic in topics}
    candidates = []
    for group, center in groups:
        if len(group) < min_size:
            break
        examples = sorted(group, key=lambda prompt: -float(prompt.vector @ center))[:3]
        name = suggested_name(group, examples[0].text)
        unique_name = name
        suffix = 2
        while unique_name.casefold() in names:
            unique_name = f"{name} ({suffix})"
            suffix += 1
        names.add(unique_name.casefold())
        candidates.append({
            "unique_prompts": len(group),
            "occurrences": sum(prompt.occurrences for prompt in group),
            "representative_line_numbers": [prompt.line for prompt in examples],
            "suggested_topic": {
                "name": unique_name,
                "description": f"Requests similar to: {examples[0].text}",
                "examples": {"positive": [prompt.text for prompt in examples]},
            },
        })
    counts["ungrouped_unique"] = len(prompts) - sum(c["unique_prompts"] for c in candidates)
    return {"model": "minilm", "confidence_threshold": cutoff, "similarity_threshold": similarity,
            "min_cluster_size": min_size, "counts": counts, "candidates": candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help='JSON Lines file with one {"text": "..."} per line')
    parser.add_argument("--config", type=Path, default=ROOT / "topics.yaml")
    parser.add_argument("--similarity", type=float, default=.60, help="Minimum cosine similarity (default: 0.60)")
    parser.add_argument("--min-cluster-size", type=int, default=3, help="Minimum distinct prompts (default: 3)")
    parser.add_argument("--output", type=Path, help="Write to a new JSON file instead of stdout")
    parser.set_defaults(max_tokens=None, threshold=None, verbose=False)
    args = parser.parse_args()
    if not 0 <= args.similarity <= 1:
        parser.error("--similarity must be between 0 and 1")
    if args.min_cluster_size < 2:
        parser.error("--min-cluster-size must be at least 2")
    try:
        config = load_config(args.config, args)
        if args.output and args.output.exists():
            raise FileExistsError(f"Choose a new output path: {args.output}")
        with args.input.open("rb") as stream:
            report = discover(stream, Encoder("minilm"), config, args.similarity, args.min_cluster_size)
        result = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(result)
        else:
            sys.stdout.write(result)
    except Exception as exc:
        parser.exit(2, f"Discovery failed: {exc}\n")


if __name__ == "__main__":
    main()
