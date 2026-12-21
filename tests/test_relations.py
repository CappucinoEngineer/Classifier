"""Structural checks, independent of model downloads and test prompts."""
import unittest

import numpy as np

from relations import _ancestors, infer_parents


def topic(name, description, **examples):
    return {"name": name, "description": description, "examples": examples}


def identical_vectors(texts):
    # Even maximum cosine similarity cannot determine direction by itself.
    return np.ones((len(texts), 1), dtype=np.float32)


class RelationshipTests(unittest.TestCase):
    def test_chain_and_siblings(self):
        labels = [
            topic("Payments", "Payment transactions, cards and refunds."),
            topic("Card payments", "Payments using cards."),
            topic("Declined card payments", "Failed payments with cards."),
            topic("Pending card payments", "Card payments awaiting confirmation."),
        ]
        self.assertEqual(infer_parents(labels, identical_vectors),
                         [set(), {0}, {0, 1}, {0, 1}])
        self.assertEqual(infer_parents(labels[::-1], identical_vectors),
                         [{2, 3}, {2, 3}, {3}, set()])

    def test_related_peers_and_synonyms_do_not_suppress(self):
        labels = [topic("Schedule", "Organize daily tasks."),
                  topic("Planner", "Organize daily tasks."),
                  topic("Task priority", "Organize daily tasks."),
                  topic("Task order", "Organize daily tasks.")]
        self.assertEqual(infer_parents(labels, identical_vectors), [set()] * 4)

    def test_description_links_different_titles(self):
        labels = [topic("Travel", "Travel booking, cancellation and trips."),
                  topic("Flight cancellation", "Cancelling travel arrangements.")]
        self.assertEqual(infer_parents(labels, identical_vectors), [set(), {0}])

    def test_negative_examples_veto_transitive_links(self):
        labels = [
            topic("Payments", "Payment transactions, cards and refunds.",
                  negative=["My transaction failed"]),
            topic("Card payments", "Payments using cards."),
            topic("Declined card payments", "Failed payments with cards.",
                  positive=["My transaction failed"]),
        ]
        self.assertEqual(infer_parents(labels, identical_vectors),
                         [set(), {0}, {1}])

    def test_conflicting_examples(self):
        labels = [topic("Prescription", "Prescription and pharmacy services.",
                        negative=["I ran out of medicine"]),
                  topic("Refill prescription", "Refill a prescription.",
                        positive=["I ran out of medicine"])]
        self.assertEqual(infer_parents(labels, identical_vectors), [set(), set()])

    def test_cycle_removal_preserves_unrelated_links(self):
        self.assertEqual(_ancestors([{1}, {2}, {0, 3}, {4}, set()]),
                         [set(), set(), {3, 4}, {4}, set()])

    def test_trivial_input_skips_encoding(self):
        self.assertEqual(infer_parents([], None), [])
        self.assertEqual(infer_parents([topic("Test", "Sample")], None), [set()])
