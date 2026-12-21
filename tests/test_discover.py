"""End-to-end checks for offline discovery with the local MiniLM assets."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.fetch import VARIANT


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "minilm"
BREAD = (
    "How do I make sourdough bread?",
    "How can I bake sourdough bread?",
    "What is the best way to bake a sourdough loaf?",
)
CARD = "Why was my card declined?"


@unittest.skipUnless(
    (MODEL / VARIANT).is_file() and (MODEL / "tokenizer.json").is_file(),
    "Requires local MiniLM assets",
)
class DiscoveryCommandTests(unittest.TestCase):
    def setUp(self):
        work = ROOT / ".work"
        work.mkdir(exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix="discovery-tests-", dir=work))
        self.config = self.directory / "topics.json"
        self.config.write_text(json.dumps({
            "classifier": {"max_tokens": 64},
            "topics": [{
                "name": "Declined card payment",
                "description": "A card purchase was rejected at checkout.",
                "examples": {"positive": [CARD]},
            }],
        }), encoding="utf-8")
        self.inputs = self.directory / "prompts.jsonl"
        prompts = [CARD, *BREAD, BREAD[0], "How many moons orbit Jupiter?",
                   CARD + " " + BREAD[0], "bank " * 65]
        self.inputs.write_text(
            "".join(json.dumps({"text": prompt}) + "\n" for prompt in prompts)
            + "{broken\n",
            encoding="utf-8",
        )

    def run_discovery(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "discover.py", str(self.inputs), "--config",
             str(self.config), "--similarity", "0.8", *args],
            cwd=ROOT,
            env={**os.environ, "MINILM_BACKEND": "onnx", "MINILM_SCORER": "baseline"},
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_groups_unmatched_prompts_and_preserves_configuration(self):
        original = self.config.read_bytes()
        output = self.directory / "review.json"
        process = self.run_discovery("--output", str(output))
        self.assertEqual(process.returncode, 0, process.stderr)
        report = json.loads(output.read_text(encoding="utf-8"))
        expected_counts = {
            "input_records": 9,
            "invalid_records": 1,
            "oversized_records": 1,
            "matched_records": 2,
            "unmatched_records": 5,
            "unique_unmatched": 4,
            "ungrouped_unique": 1,
        }
        for field, count in expected_counts.items():
            self.assertEqual(report["counts"][field], count, field)
        self.assertEqual(len(report["candidates"]), 1)
        candidate = report["candidates"][0]
        self.assertEqual(candidate["unique_prompts"], 3)
        self.assertEqual(candidate["occurrences"], 4)
        lines = candidate["representative_line_numbers"]
        examples = candidate["suggested_topic"]["examples"]["positive"]
        self.assertTrue(lines)
        self.assertTrue(all(2 <= line <= 4 for line in lines))
        self.assertEqual(examples, [BREAD[line - 2] for line in lines])
        self.assertTrue(candidate["suggested_topic"]["name"].strip())
        self.assertTrue(candidate["suggested_topic"]["description"].strip())
        self.assertEqual(self.config.read_bytes(), original)

    def test_refuses_to_overwrite_configuration_as_report(self):
        original = self.config.read_bytes()
        process = self.run_discovery("--output", str(self.config))
        self.assertNotEqual(process.returncode, 0)
        self.assertEqual(self.config.read_bytes(), original)
