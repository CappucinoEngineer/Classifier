import unittest
from unittest.mock import Mock

from encoder import normalized, np
from scoring import Scorer, competition_features


class CompetitionTests(unittest.TestCase):
    def test_batched_scores_handle_ties_and_cap_extreme_margins(self):
        logits = np.array([[2., 2., -11.], [-1., 1., 4.]])
        result = competition_features(logits)
        np.testing.assert_array_equal(result[..., 0], logits)
        np.testing.assert_array_equal(result[..., 1], [[0., 0., -10.], [-5., -3., 3.]])

    def test_single_configured_topic_has_no_rival(self):
        np.testing.assert_array_equal(competition_features(np.array([3.])), [[3., 0.]])

    def test_predict_projects_prompt_just_like_configuration_vectors(self):
        engine = Scorer.__new__(Scorer)
        engine.encoder = Mock()
        engine.encoder.vector.return_value = np.array([1., 2.])
        engine.transform = np.diag([2., .5])
        engine.index = Mock()
        engine.index.features.return_value = np.array([[1.], [0.]])
        engine.coef, engine.intercept, engine.competition = np.array([1.]), 0., [1., .5, 0.]
        scores = engine.predict("message", [1])
        np.testing.assert_allclose(engine.index.features.call_args.args[1], normalized(np.array([2., 1.])))
        np.testing.assert_allclose(scores, 1 / (1 + np.exp([-1.5, .5])))
