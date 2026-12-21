import json
import unittest

from evaluate import parse, rate, summarize
from evaluation.cases import Case, DATA, normalized, suite


def prediction(*names, mixed=False, unmatched=False):
    return json.dumps({"topics": [{"name": n, "confidence": 0.97} for n in names],
                       "mixed_topic": mixed, "has_unmatched_request": unmatched})


class ProtocolTests(unittest.TestCase):
    def test_missed_labels_abstentions_and_unrelated_inputs(self):
        cases = [
            Case("", ("a",), "single", ""),
            Case("", ("a", "b"), "two_known", ""),
            Case("", (), "unknown", ""),
            Case("", ("a",), "mixed_unknown", ""),
        ]
        rows = [prediction(), prediction("b"), prediction("a"), prediction("a", mixed=True)]
        report = summarize(cases, rows, {"a", "b"})
        scores = report["metrics"]
        self.assertEqual(report["status"], "fail")
        self.assertAlmostEqual(scores["precision"]["rate"], 2 / 3, places=6)
        self.assertEqual(scores["recall"]["rate"], 0.5)
        self.assertEqual(scores["false_match"]["rate"], 1)
        self.assertEqual(scores["mixed_miss"]["rate"], 1)

    def test_confidence_and_count_boundaries(self):
        self.assertIsNone(rate(0, 0)["rate"])
        self.assertGreater(rate(0, 100)["wilson95"][1], 0.01)
        self.assertLess(rate(0, 400)["wilson95"][1], 0.01)
        with self.assertRaises(ValueError):
            parse(prediction("a", "a"), {"a"})
        with self.assertRaises(ValueError):
            parse(prediction("a").replace("0.97", "0.95"), {"a"})

    def test_no_results_cannot_pass(self):
        report = summarize([Case("", ("a",), "single", "")], [prediction()], {"a"})
        self.assertEqual(report["status"], "fail")
        self.assertIn("precision", report["insufficient_evidence"])
        report = summarize([Case("", (), "unknown", "")], ["{}"], {"a"})
        self.assertIn("invalid_response", report["failed"])

    @unittest.skipUnless(all((DATA / path).exists() for path in
                             ("clinc.json", "bank.csv", "xstest.csv")), "Fetch data first")
    def test_no_configuration_example_leaks_and_all_labels_have_tests(self):
        domains = []
        for domain in ("general", "safety"):
            seen = set()
            for level in ("broad", "intent", "mixed"):
                topics, cases = suite(domain, level)
                samples = {normalized(t) for item in topics
                           for group in item["examples"].values() for t in group}
                prompts = {normalized(c.text) for c in cases}
                self.assertFalse(samples & prompts)
                self.assertEqual(len(topics), 25)
                self.assertEqual({t["name"] for t in topics}, {k for c in cases for k in c.labels})
                seen.update(prompts)
            domains.append(seen)
        self.assertFalse(domains[0] & domains[1])
