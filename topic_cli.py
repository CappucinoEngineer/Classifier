import argparse
import json
from pathlib import Path
import re
import sys

from encoder import Encoder, ROOT
from scoring import Scorer, words
from relations import infer_parents
import yaml


class ConfigError(ValueError):
    pass


def threshold(raw):
    if raw is None or str(raw).lower() in ("off", "null"):
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ConfigError("Expected a threshold between 0 and 1 or 'off'")
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError("Expected a threshold between 0 and 1 or 'off'") from exc
    if not 0 <= value <= 1:
        raise ConfigError("Threshold must be between 0 and 1")
    return value


def check_keys(value, allowed):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ConfigError(f"Expected a mapping with keys from {allowed}")


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def load_config(path, args):
    text = path.read_text(encoding="utf-8")
    cfg = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    check_keys(cfg, ["classifier", "topics"])
    settings = cfg.get("classifier", {})
    check_keys(settings, ["confidence_threshold", "max_tokens", "verbose", "max_topics"])
    topics = cfg.get("topics")
    if not isinstance(topics, list) or not topics:
        raise ConfigError("At least one topic is required")
    seen = set()
    for t in topics:
        check_keys(t, ["name", "description", "examples"])
        if not all(nonempty(t.get(k)) for k in ("name", "description")):
            raise ConfigError("Every topic needs a name and description")
        key = t["name"].strip().casefold()
        if key in seen:
            raise ConfigError(f"Duplicate topic: {key}")
        seen.add(key)
        ex = t.get("examples", {})
        if isinstance(ex, list):
            ex = t["examples"] = {"positive": ex}
        check_keys(ex, ["positive", "negative"])
        for items in ex.values():
            if not isinstance(items, list) or not all(nonempty(x) for x in items):
                raise ConfigError("Examples must be lists of nonempty strings")
    limit = args.max_tokens if args.max_tokens is not None else settings.get("max_tokens", 512)
    top = settings.get("max_topics", 3)
    verbosity = settings.get("verbose", False)
    if type(limit) is not int or limit < 1 or type(top) is not int or not 1 <= top <= 3:
        raise ConfigError("max_tokens must be positive and max_topics must be in 1..3")
    if type(verbosity) is not bool:
        raise ConfigError("verbose must be a boolean")
    raw = args.threshold if args.threshold is not None else settings.get("confidence_threshold", .95)
    return topics, limit, top, threshold(raw), args.verbose or verbosity


# Split explicit second requests; avoid splitting noun lists like "credit and debit cards".
BOUNDARY = re.compile(
    r"(?:[.!?;]+(?:\s+|$)|[\r\n]+|\s*(?:,\s*)?\b(?:and|also|then|plus|but)\s+"
    r"(?=(?:please|also|then|i|my|what|where|why|when|which|who|how|can|could|would|"
    r"write|explain|draft|give|tell|list|show|sing|compare|book|cancel|plan|create|"
    r"find|help|check|send|make|review|generate|translate|calculate|solve|recommend|"
    r"describe|summarize|teach|predict|build|provide|draw|order|reset)\b))", re.I)


def requests_in(text):
    parts = [x.strip(" ,") for x in BOUNDARY.split(text)]
    # Ignore greetings and punctuation-only fragments unless they are the entire input.
    useful = [x for x in parts if words(x) and x.lower() not in ("hi", "hello", "thanks", "thank you")]
    return list(dict.fromkeys(useful)) if len(useful) > 1 else [text]


def rank(scores, parents, cutoff):
    candidates = {i for i, value in enumerate(scores) if cutoff is None or value > cutoff}
    if cutoff is None:
        return candidates
    hidden = set().union(*(parents[i] for i in candidates))
    return candidates - hidden


class Classifier:
    def __init__(self, encoder, config):
        self.encoder = encoder
        self.topics, self.limit, self.top, self.cutoff, self.verbose = config
        self.scorer = Scorer(encoder, self.topics)
        self.parents = infer_parents(self.topics, encoder.encode)

    def classify(self, text):
        if not nonempty(text):
            return {"error": "invalid_text"}
        ids = self.encoder.tokens(text)
        if len(ids) > self.limit:
            return {"error": "input_too_long", "max_tokens": self.limit, "input_tokens": len(ids)}
        parts = requests_in(text)
        merged = {}
        evidence = set()
        unmatched = False
        for part in parts:
            scores = self.scorer.predict(part, ids if part == text else self.encoder.tokens(part))
            keep = rank(scores, self.parents, self.cutoff)
            for i in keep:
                merged[i] = max(merged.get(i, 0), float(scores[i]))
            if self.verbose:
                covered = rank(scores, self.parents, self.scorer.coverage_cutoff)
                if covered:
                    evidence.add(min(covered, key=lambda i: (-scores[i], i)))
                else:
                    unmatched = True
        order = sorted(merged, key=lambda i: (-merged[i], i))[:self.top]
        result = {"topics": [{"name": self.topics[i]["name"], "confidence": merged[i]} for i in order]}
        if self.verbose:
            result.update(mixed_topic=len(evidence) + int(unmatched) > 1,
                          has_unmatched_request=unmatched)
        return result


def parse_args():
    p = argparse.ArgumentParser(description="Classify English text offline using local topic definitions.")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--stream", action="store_true", help='JSON Lines on stdin, one {"text": "..."} per line')
    source.add_argument("--text", help="Classify one prompt and exit")
    p.add_argument("--config", type=Path, default=ROOT/"topics.yaml")
    p.add_argument("--model", choices=["potion", "minilm"], default="minilm")
    p.add_argument("--threshold", help="Strict minimum confidence (0..1) or off")
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--verbose", action="store_true", help="Include mixed and unmatched flags")
    return p.parse_args()


def stamp(path):
    st = path.stat()
    return st.st_ino, st.st_mtime_ns, st.st_size


def emit(obj):
    print(json.dumps(obj, separators=(",", ":"), allow_nan=False), flush=True)


def main():
    args = parse_args()
    try:
        current = stamp(args.config)
        cfg = load_config(args.config, args)
        encoder = Encoder(args.model)
        engine = Classifier(encoder, cfg)
    except Exception as exc:
        print(f"Startup failed: {exc}", file=sys.stderr)
        return 2
    if not args.stream:
        result = engine.classify(args.text)
        emit(result)
        return 1 if "error" in result else 0
    for line in sys.stdin.buffer:
        try:
            version = stamp(args.config)
            if version != current:
                current = version
                engine = Classifier(encoder, load_config(args.config, args))
        except Exception as exc:
            print(f"Keeping previous configuration: {exc}", file=sys.stderr, flush=True)
        try:
            item = json.loads(line)
            if not isinstance(item, dict) or not nonempty(item.get("text")):
                raise ValueError
            item["text"].encode("utf-8")
        except (ValueError, RecursionError):
            emit({"error": "invalid_request"})
            continue
        emit(engine.classify(item["text"]))
    return 0
