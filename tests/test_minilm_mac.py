import sys
import unittest
from pathlib import Path

from encoder import np
from minilm_numpy import MacMiniLM


WEIGHTS = Path(__file__).resolve().parents[1] / "models/minilm/model.safetensors"


@unittest.skipUnless(sys.platform == "darwin" and WEIGHTS.exists(), "Requires local Mac MiniLM weights")
class MacMiniLMTests(unittest.TestCase):
    def test_forward_matches_pytorch_reference(self):
        # Mean-pooled first eight components, independently evaluated using
        # PyTorch scaled_dot_product_attention, layer_norm and exact GELU.
        model = MacMiniLM(WEIGHTS)
        states = model.forward(np.array([101, 2054, 2003, 2023, 1029, 102]))
        self.assertEqual(states.shape, (6, 384))
        np.testing.assert_allclose(states.mean(axis=0)[:8], [
            -0.380551, 0.228409, -0.029975, 0.108844, 0.019515,
            -0.193660, 0.424128, 0.116934,
        ], atol=0.0035, rtol=0)
