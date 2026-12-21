"""End-to-end CLI benchmark. Run on a quiet server, e.g. python3 bench.py > run.json.

Measure the fixed-rate caller's experience, including pipe delays. Never pass
diagnostic output back through the JSON protocol. Does not impose CPU/RAM limits.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import select
import subprocess
import sys
from threading import Thread
import time

import yaml

ROOT = Path(__file__).resolve().parent
CLI = str(ROOT / "classifier")
DEADLINE_MS = 50
SHORT = "Why did my card get declined?"
MIXED = "Can you cancel my flight and write a poem about the moon?"
# Each word and punctuation mark is one WordPiece in both shipped vocabularies.
CONTEXT = (
    "the bank statement for this month contains the following items from the last "
    "visit to the city and a list of transactions used to pay for food and other "
    "travel expenses including the cost of the hotel room and two tickets for a "
    "flight to London in early June ,"
).split()  # 50 tokens


def workload(limit):
    # Keep each stress prompt contiguous so deduplication of repeated sentences
    # cannot turn a long input into a much shorter inference workload.
    def padded(n):
        repeats, extra = divmod(n - 7, len(CONTEXT))
        return " ".join(CONTEXT * repeats + CONTEXT[:extra] + [SHORT])

    return {"short": SHORT, "mixed": MIXED, "context": padded(100), "limit": padded(limit)}


def request(text):
    return (json.dumps({"text": text}) + "\n").encode()


def valid(line, verbose):
    try:
        result = json.loads(line)
        labels = result["topics"]
        if "error" in result or not isinstance(labels, list) or len(labels) > 3:
            return False
        if verbose and not all(isinstance(result[k], bool)
                               for k in ("mixed_topic", "has_unmatched_request")):
            return False
        scores = [item["confidence"] for item in labels]
        return (all(isinstance(item["name"], str) for item in labels)
                and all(type(x) in (int, float) and 0 <= x <= 1 for x in scores)
                and scores == sorted(scores, reverse=True))
    except (KeyError, TypeError, ValueError):
        return False


def summary(times):
    # Nearest rank, with a missing or invalid response ordered last.
    values = sorted(t if t is not None else math.inf for t in times)

    def percentile(p):
        value = values[math.ceil(p * len(values)) - 1]
        return round(value, 3) if math.isfinite(value) else None

    return {
        "requests": len(values),
        "errors": values.count(math.inf),
        "missed_50ms": sum(t > DEADLINE_MS for t in values),
        "p50_ms": percentile(.50),
        "p95_ms": percentile(.95),
        "p99_ms": percentile(.99),
    }


def cold(cmd, verbose):
    start = time.perf_counter()
    result = subprocess.run([*cmd, "--text", SHORT], capture_output=True, timeout=30)
    elapsed = time.perf_counter() - start
    if result.returncode or not valid(result.stdout, verbose):
        raise RuntimeError(f"Single prompt failed: {result.stderr[:500]!r} {result.stdout[:500]!r}")
    return round(elapsed * 1000, 3)


def wait_and_measure(proc, deadline):
    """Reap this child directly for its process peak, independent of earlier runs."""
    while time.perf_counter() < deadline:
        pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
        if pid:
            proc.returncode = os.waitstatus_to_exitcode(status)
            return usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        time.sleep(.01)
    raise TimeoutError("Streaming process did not exit after its input closed")


def stream(cmd, verbose, limit, count, rps):
    payloads = [(name, request(text)) for name, text in workload(limit).items()]
    # Start with the long case, even for an abbreviated smoke test.
    schedule = [payloads[(i - 1) % len(payloads)] for i in range(count)]
    received = []
    start = time.perf_counter()
    with subprocess.Popen([*cmd, "--stream"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        def send():
            # Do not wait for the previous response. Backlog is part of latency.
            try:
                for index, (_, line) in enumerate(schedule):
                    delay = origin + index / rps - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    proc.stdin.write(line)
                    proc.stdin.flush()
            except (BrokenPipeError, ValueError):
                return

        def read():
            for line in proc.stdout:
                received.append((time.perf_counter(), line))

        try:
            proc.stdin.write(request(SHORT))
            proc.stdin.flush()
            if not select.select([proc.stdout], [], [], 30)[0]:
                raise TimeoutError("No initial response in 30 seconds")
            first = proc.stdout.readline()
            first_ms = (time.perf_counter() - start) * 1000
            if not valid(first, verbose):
                raise RuntimeError(f"Invalid initial streaming response: {first[:500]!r}")
            reader = Thread(target=read, daemon=True)
            reader.start()
            origin = time.perf_counter()
            writer = Thread(target=send, daemon=True)
            writer.start()
            deadline = origin + count / rps + 30
            writer.join(max(0, deadline - time.perf_counter()))
            if writer.is_alive():
                raise TimeoutError("Streaming process stopped reading input")
            proc.stdin.close()
            peak = wait_and_measure(proc, deadline)
            reader.join(timeout=1)
            if proc.returncode or reader.is_alive() or len(received) != count:
                raise RuntimeError(f"Streaming process exited {proc.returncode}, "
                                   f"received {len(received)} of {count} responses")
        finally:
            if proc.poll() is None:
                proc.kill()

    groups = {}
    times = []
    for i, ((name, _), (end, line)) in enumerate(zip(schedule, received)):
        latency = (end - (origin + i / rps)) * 1000
        if latency < 0 or not valid(line, verbose):
            latency = None
        times.append(latency)
        groups.setdefault(name, []).append(latency)
    stats = summary(times)
    return {
        "startup_to_first_ms": round(first_ms, 3),
        "stream_peak_rss_bytes": peak,
        "stream_elapsed_ms": round((received[-1][0] - origin) * 1000, 3),
        "overall": stats,
        "by_prompt": {k: summary(v) for k, v in groups.items()},
        "within_latency_target": (stats["missed_50ms"] * 20 <= count) if limit == 512 else None,
    }


def environment():
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    elif sys.platform == "linux":
        info = Path("/proc/cpuinfo").read_text()
        cpu = next((line.split(":", 1)[1].strip() for line in info.splitlines()
                    if line.startswith("model name")), cpu)
    limits = {}
    for name in ("cpu.max", "memory.max"):
        path = Path("/sys/fs/cgroup") / name
        if path.is_file():
            limits[name] = path.read_text().strip()
    return {"platform": platform.platform(), "cpu": cpu, "python": platform.python_version(),
            "visible_cgroup_root": limits,
            "affinity_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["potion", "minilm"], default="minilm")
    parser.add_argument("--config", type=Path, default=ROOT / "topics.yaml")
    parser.add_argument("--requests", type=int, default=100, help="per combination, after startup")
    parser.add_argument("--rps", type=float, default=5)
    parser.add_argument("--limits", nargs="+", type=int, choices=[512, 1024], default=[512, 1024])
    parser.add_argument("--modes", nargs="+", choices=["compact", "verbose"],
                        default=["compact", "verbose"])
    args = parser.parse_args()
    if not (1 <= args.requests and 0 < args.rps < math.inf):
        parser.error("requests and rps must be positive and finite")
    contents = args.config.read_bytes()
    config = yaml.safe_load(contents)
    topics = config["topics"]
    report = {
        "model": args.model, "backend": os.environ.get("MINILM_BACKEND", "onnx") if args.model == "minilm" else "static",
        "scorer": os.environ.get("MINILM_SCORER", "baseline") if args.model == "minilm" else "baseline",
        "host": environment(), "config_sha256": hashlib.sha256(contents).hexdigest(),
        "topic_count": len(topics), "offered_rps": args.rps,
        "method": ("Fixed schedule. Startup excluded. Synthetic mixed lengths. "
                   "Null percentile means invalid output. 1024 is comparison-only. "
                   "Resource limits must be imposed externally."),
        "tokens_per_prompt": {"short": 7, "mixed": 13, "context": 100, "limit": "configured maximum"},
        "runs": [],
    }
    for limit in args.limits:
        for mode in args.modes:
            verbose = mode == "verbose"
            cmd = [CLI, "--config", str(args.config), "--model", args.model, "--max-tokens", str(limit)]
            if verbose:
                cmd.append("--verbose")
            single = cold(cmd, verbose)
            measurements = stream(cmd, verbose, limit, args.requests, args.rps)
            report["runs"].append({"limit": limit, "mode": mode, "single_prompt_ms": single,
                                   **measurements})
    if contents != args.config.read_bytes():
        raise RuntimeError("Configuration changed during benchmark")
    # getrusage reports the largest child peak across all runs (KiB on Linux).
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    report["peak_child_rss_bytes"] = peak if sys.platform == "darwin" else peak * 1024
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
