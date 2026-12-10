import pathlib
import sys
import unittest

import chess
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import benchmark_strength
from policy_map import POLICY_SIZE, move_to_index


class StrengthBenchmarkTests(unittest.TestCase):
    def test_raw_nn_diagnostic_masks_illegal_logits(self):
        e4 = move_to_index(chess.Move.from_uci("e2e4"))
        d4 = move_to_index(chess.Move.from_uci("d2d4"))
        illegal = move_to_index(chess.Move.from_uci("a1a8"))

        class Model:
            def predict(self, features, batch_size, verbose):
                logits = np.full((len(features), POLICY_SIZE), -1000.0, dtype=np.float32)
                logits[:, e4], logits[:, d4], logits[:, illegal] = 10.0, 9.0, 1e6
                return [logits, np.zeros((len(features), 1), dtype=np.float32)]

        result = benchmark_strength.nn_alignment(Model(), [{
            "source": "stockfish", "fen": chess.STARTING_FEN,
            "policy_version": 2, "policy": [[e4, 1.0]],
        }], positions=1)
        self.assertEqual(result["positions"], 1)
        self.assertEqual(result["top_move_accuracy"], 1.0)
        self.assertAlmostEqual(result["alignment"], 1 / (1 + np.exp(-1)), places=6)


if __name__ == "__main__":
    unittest.main()
