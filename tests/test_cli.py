"""Black-box tests of the actual executable, model, and JSON protocol."""

import json
from pathlib import Path
import select
import subprocess
import tempfile
import time
import unittest

import yaml

import bench
from tools.fetch import VARIANT

ROOT = Path(__file__).resolve().parents[1]
CLI = str(ROOT / "classifier")
PROMPT = "Why was my card declined?"
TOPICS = {
    "topics": [
        {"name": name, "description": description}
        for name, description in [
            ("Card payments", "A declined card payment or rejected transaction."),
            ("Flight status", "Check whether a flight was delayed."),
            ("Weather", "Forecasts for rain and sunshine."),
            ("Cooking", "Find recipes for home cooking."),
        ]
    ]
}


def invoke(*options, stdin=None):
    return subprocess.run([CLI, *options], input=stdin, capture_output=True,
                          timeout=25, text=True, cwd=ROOT)


class BenchmarkTests(unittest.TestCase):
    def test_p95_counts_errors_and_includes_exact_deadline(self):
        self.assertEqual(bench.summary([50] * 19 + [None])["p95_ms"], 50)
        failures = bench.summary([49] * 18 + [None, None])
        self.assertIsNone(failures["p95_ms"])
        self.assertEqual(failures["missed_50ms"], 2)
        self.assertEqual(failures["errors"], 2)

    def test_invalid_responses_cannot_pass_the_latency_gate(self):
        self.assertFalse(bench.valid(b'{"error":"invalid_request"}', False))
        self.assertFalse(bench.valid(b'{"topics":[{"name":"A","confidence":1.1}]}', False))
        self.assertFalse(bench.valid(b'{"topics":[]}', True))
        self.assertTrue(bench.valid(b'{"topics":[]}', False))


class CommandLineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = ROOT / ".work"
        work.mkdir(exist_ok=True)
        cls.directory = Path(tempfile.mkdtemp(prefix="cli-tests-", dir=work))
        cls.config = cls.directory / "topics.json"
        cls.config.write_text(json.dumps(TOPICS), encoding="utf-8")
        cls.options = ["--config", str(cls.config), "--model", "potion"]

    @unittest.skipUnless((ROOT / "models/minilm" / VARIANT).exists(), "Requires MiniLM assets")
    def test_default_model_matches_explicit_minilm(self):
        options = ["--config", str(self.config), "--threshold", "off", "--text", PROMPT]
        default = self.successful(*options)
        self.assertEqual(default, self.successful("--model", "minilm", *options))
        self.assertTrue(default[0]["topics"])

    def successful(self, *options, stdin=None):
        proc = invoke(*options, stdin=stdin)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return [json.loads(line) for line in proc.stdout.splitlines()]

    def test_stream_and_single_match_across_config_formats(self):
        yaml_path = self.directory / "topics.yaml"
        yaml_path.write_text(yaml.safe_dump(TOPICS), encoding="utf-8")
        (compact,) = self.successful(*self.options, "--threshold", "off", "--text", PROMPT)
        (verbose,) = self.successful(
            "--config", str(yaml_path), "--model", "potion", "--threshold", "off",
            "--stream", "--verbose", stdin=json.dumps({"text": PROMPT}) + "\n",
        )
        self.assertEqual(set(compact), {"topics"})
        self.assertEqual(compact["topics"], verbose["topics"])
        for key in ("mixed_topic", "has_unmatched_request"):
            self.assertIsInstance(verbose[key], bool)
        topics = compact["topics"]
        self.assertEqual(len(topics), 3)
        self.assertEqual(len({topic["name"] for topic in topics}), 3)
        scores = [topic["confidence"] for topic in topics]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0 <= score <= 1 for score in scores))

    def test_no_match_at_threshold_one(self):
        (result,) = self.successful(*self.options, "--threshold", "1", "--text", PROMPT)
        self.assertEqual(result, {"topics": []})

    def test_token_boundaries_and_stream_recovery(self):
        for limit in (512, 1024):
            with self.subTest(limit=limit):
                # "bank" is a single token in both supported vocabularies.
                messages = [json.dumps({"text": "bank " * n})
                            for n in (limit - 1, limit, limit + 1)]
                messages += ["{broken", json.dumps({"text": PROMPT})]
                lines = self.successful(*self.options, "--stream", "--max-tokens", str(limit),
                                        stdin="\n".join(messages) + "\n")
                self.assertEqual(len(lines), len(messages))
                for i in (0, 1, 4):
                    self.assertIn("topics", lines[i])
                self.assertEqual(lines[2]["error"], "input_too_long")
                self.assertEqual(lines[2]["max_tokens"], limit)
                self.assertEqual(lines[2]["input_tokens"], limit + 1)
                self.assertNotIn("topics", lines[2])
                self.assertIn("error", lines[3])

    def test_invalid_configuration_stops_startup(self):
        malformed = self.directory / "invalid.yaml"
        malformed.write_text("topics: [", encoding="utf-8")
        result = invoke("--config", str(malformed), "--text", PROMPT)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Traceback", result.stderr)
        self.assertTrue(result.stderr or result.stdout)

    def test_reloads_keep_last_good_config_and_flush_each_line(self):
        path = self.directory / "live.json"

        def configure(name):
            path.write_text(json.dumps({"topics": [{"name": name, "description": PROMPT}]}),
                            encoding="utf-8")

        configure("Before")
        cmd = [CLI, "--stream", "--config", str(path), "--model", "potion", "--threshold", "off"]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, cwd=ROOT) as proc:
            def ask():
                proc.stdin.write(json.dumps({"text": PROMPT}).encode() + b"\n")
                proc.stdin.flush()
                self.assertTrue(select.select([proc.stdout], [], [], 10)[0], "No flushed response")
                return json.loads(proc.stdout.readline())["topics"][0]["name"]

            try:
                self.assertEqual(ask(), "Before")
                path.write_text("{", encoding="utf-8")
                self.assertEqual(ask(), "Before")
                configure("After")
                timeout = time.monotonic() + 5
                while ask() == "Before" and time.monotonic() < timeout:
                    time.sleep(.1)
                self.assertEqual(ask(), "After")
                proc.stdin.close()
                self.assertEqual(proc.wait(timeout=10), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
