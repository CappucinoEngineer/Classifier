"""Exercise per-request coverage independently of model scores and display filtering."""
import unittest
from unittest.mock import Mock

from topic_cli import Classifier


class CoverageTests(unittest.TestCase):
    def setUp(self):
        encoder = Mock()
        encoder.tokens.side_effect = str.split
        self.engine = Classifier.__new__(Classifier)
        self.engine.encoder = encoder
        self.engine.topics = [{"name": name} for name in ("Sports", "Tennis", "Weather")]
        self.engine.limit = 512
        self.engine.top = 3
        self.engine.verbose = True
        self.engine.parents = [set(), {0}, set()]
        self.engine.scorer = Mock(coverage_cutoff=.8)
        scores = {
            "explain scoring in tennis": [.95, .9, .1],
            "what is today's forecast": [.1, .1, .9],
            "write a poem": [.2, .1, .3],
        }
        self.engine.scorer.predict.side_effect = lambda text, ids: scores[text.lower()]

    def test_coverage_ignores_display_threshold_and_uses_specific_topic(self):
        text = "Explain scoring in tennis. What is today's forecast"
        self.engine.cutoff = 1
        self.assertEqual(self.engine.classify(text), {
            "topics": [], "mixed_topic": True, "has_unmatched_request": False,
        })
        self.engine.cutoff = .8
        self.assertEqual(self.engine.classify("Explain scoring in tennis"), {
            "topics": [{"name": "Tennis", "confidence": .9}],
            "mixed_topic": False,
            "has_unmatched_request": False,
        })

    def test_threshold_off_preserves_ranking_for_unmatched_requests(self):
        self.engine.cutoff = None
        result = self.engine.classify("Write a poem")
        self.assertEqual([item["name"] for item in result["topics"]], ["Weather", "Sports", "Tennis"])
        self.assertTrue(result["has_unmatched_request"])
        self.assertFalse(result["mixed_topic"])
        result = self.engine.classify("Explain scoring in tennis and write a poem")
        self.assertTrue(result["has_unmatched_request"])
        self.assertTrue(result["mixed_topic"])
