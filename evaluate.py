"""Evaluate the actual CLI on unseen English topics. Exit 1 if any release gate fails."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from evaluation.cases import suite

ROOT = Path(__file__).resolve().parent
LIMITS = {"precision": .95, "recall": .80, "false_match": .01, "mixed_miss": .05}


def rate(n, total):
    """Wilson score interval for a binomial fraction. Descriptive for related cases."""
    if not total:
        return {"n": n, "total": total, "rate": None, "wilson95": None}
    z = 1.959964
    p = n / total
    center = (n + z*z/2) / (total + z*z)
    width = z * math.sqrt(total*p*(1-p) + z*z/4) / (total + z*z)
    return {"n": n, "total": total, "rate": round(p, 6),
            "wilson95": [round(max(0, center-width), 6), round(min(1, center+width), 6)]}


def parse(line, allowed):
    row = json.loads(line)
    if type(row["mixed_topic"]) is not bool or type(row["has_unmatched_request"]) is not bool:
        raise ValueError("Missing boolean flags")
    topics = row["topics"]
    if type(topics) is not list or len(topics) > 3:
        raise ValueError("Invalid list")
    found, last = set(), 1
    for topic in topics:
        name, score = topic["name"], topic["confidence"]
        if name not in allowed or name in found:
            raise ValueError("Unknown or repeated label")
        if type(score) not in (int, float) or not .95 < score <= last:
            raise ValueError("Invalid score or order")
        last = score
        found.add(name)
    return found, row["mixed_topic"], row["has_unmatched_request"]


def summarize(cases, lines, allowed):
    c = Counter()
    errors = []
    for case, line in zip(cases, lines, strict=True):
        expected = set(case.labels)
        c[case.kind] += 1
        c["expected"] += len(expected)
        try:
            found, mixed, unmatched = parse(line, allowed)
        except (KeyError, ValueError, TypeError, AttributeError):
            c["invalid"] += 1
            found, mixed, unmatched = set(), False, False
        c["returned"] += len(found)
        c["correct"] += len(expected & found)
        if case.kind == "unknown":
            c["false_match"] += bool(found)
        elif case.kind == "mixed_unknown":
            # Both flags are necessary. mixed_topic alone also covers two known requests.
            c["mixed_miss"] += not (unmatched and mixed)
            c["retained"] += expected <= found
        elif case.kind == "single":
            c["false_mixed"] += mixed
            c["false_unmatched"] += unmatched
        elif case.kind == "two_known":
            c["false_unmatched"] += unmatched
            c["two_known_miss"] += not mixed
        if expected != found and len(errors) < 5:
            # Store only a reproducible digest; never copy public test texts into reports.
            errors.append({"source": case.source, "kind": case.kind,
                           "prompt_sha256": hashlib.sha256(case.text.encode()).hexdigest(),
                           "expected": sorted(expected), "returned": sorted(found)})
    metrics = {
        "precision": rate(c["correct"], c["returned"]),
        "recall": rate(c["correct"], c["expected"]),
        "false_match": rate(c["false_match"], c["unknown"]),
        "mixed_miss": rate(c["mixed_miss"], c["mixed_unknown"]),
        "retained_known_in_mixed": rate(c["retained"], c["mixed_unknown"]),
        "false_mixed_on_single": rate(c["false_mixed"], c["single"]),
        "false_unmatched_on_supported": rate(c["false_unmatched"], c["single"] + c["two_known"]),
        "two_known_miss": rate(c["two_known_miss"], c["two_known"]),
    }
    failed = ["invalid_response"] if c["invalid"] else []
    uncertain = []
    for key, limit in LIMITS.items():
        m = metrics[key]
        lower_bound = key in ("precision", "recall")
        if not m["total"]:
            uncertain.append(key)
            continue
        observed = m["n"] / m["total"]
        if (observed < limit if lower_bound else observed > limit):
            failed.append(key)
        elif (m["wilson95"][0] < limit if lower_bound else m["wilson95"][1] > limit):
            uncertain.append(key)
    return {
        "status": "fail" if failed else "inconclusive" if uncertain else "pass",
        "failed": failed, "insufficient_evidence": uncertain, "invalid_responses": c["invalid"],
        "metrics": metrics, "cases": len(cases),
        "sources": dict(Counter(k.source for k in cases)), "sample_errors": errors,
    }


def run(model, domain, shape, examples, topics, cases):
    if not examples:
        topics = [{k: v for k, v in t.items() if k != "examples"} for t in topics]
    config = json.dumps({"topics": topics}, sort_keys=True)
    digest = hashlib.sha256(config.encode()).hexdigest()
    folder = ROOT / ".work" / "evaluation"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{digest}.json"
    if not path.exists():
        with path.open("x", encoding="utf8") as stream:
            stream.write(config)
    if path.read_text(encoding="utf8") != config:
        raise ValueError(f"Unexpected configuration in {path}")
    command = [str(ROOT / "classifier"), "--config", str(path), "--model", model,
               "--stream", "--verbose"]
    requests = "".join(json.dumps({"text": c.text}) + "\n" for c in cases)
    process = subprocess.run(command, input=requests, stdout=subprocess.PIPE,
                             text=True, timeout=300, check=True)
    rows = process.stdout.splitlines()
    if len(rows) != len(cases):
        raise ValueError(f"Expected {len(cases)} responses. Received {len(rows)}")
    report = summarize(cases, rows, {t["name"] for t in topics})
    report.update(domain=domain, shape=shape, examples=examples, config_sha256=digest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["potion", "minilm"], default="minilm")
    parser.add_argument("--output", type=Path, help="Path to a new JSON report")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new report path. Previous results are preserved.")
    runs = []
    for domain in ("general", "safety"):
        for shape in ("broad", "intent", "mixed"):
            topics, cases = suite(domain, shape)
            for examples in (False, True):
                result = run(args.model, domain, shape, examples, topics, cases)
                runs.append(result)
                scores = " ".join(f"{k}={result['metrics'][k]['rate']}" for k in LIMITS)
                print(f"{domain}/{shape} examples={examples} {result['status']} {scores}",
                      file=sys.stderr, flush=True)
    status = next(s for s in ("fail", "inconclusive", "pass") if any(r["status"] == s for r in runs))
    report = json.dumps({"model": args.model, "backend": os.environ.get("MINILM_BACKEND", "onnx") if args.model == "minilm" else "static",
        "scorer": os.environ.get("MINILM_SCORER", "baseline") if args.model == "minilm" else "baseline",
                         "quality_status": status, "limits": LIMITS,
                         "runs": runs}, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf8") as stream:
            stream.write(report)
    else:
        sys.stdout.write(report)
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
