import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import chess
import chess.engine
import numpy as np

ML_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import features
import fen_utils
import policy_map
import self_play
import stockfish_eval
import train
import train_fixed_eval


class PolicyMapTests(unittest.TestCase):
    def test_promotion_actions_are_unique_and_round_trip(self):
        moves = [
            chess.Move.from_uci("a7a8q"),
            chess.Move.from_uci("a7a8r"),
            chess.Move.from_uci("a7a8b"),
            chess.Move.from_uci("a7a8n"),
        ]
        indices = [policy_map.move_to_index(move) for move in moves]
        self.assertEqual(len(set(indices)), 4)
        self.assertEqual([policy_map.index_to_move(index) for index in indices], moves)

    def test_legacy_promotion_maps_to_queen_channel(self):
        board = chess.Board("8/P7/8/8/8/8/8/k6K w - - 0 1")
        legacy = chess.A7 * 64 + chess.A8
        normalized = policy_map.normalize_policy_index(legacy, board, policy_version=1)
        self.assertEqual(policy_map.index_to_move(normalized), chess.Move.from_uci("a7a8q"))


class FeatureTests(unittest.TestCase):
    def test_feature_shape_and_castling_rights(self):
        with_rights = features.board_to_features(chess.STARTING_FEN).reshape(8, 8, features.PLANES)
        without_rights = features.board_to_features(chess.STARTING_FEN.replace("KQkq", "-")).reshape(
            8, 8, features.PLANES
        )
        self.assertEqual(with_rights.shape, (8, 8, 18))
        self.assertTrue(np.all(with_rights[:, :, 13:17] == 1))
        self.assertTrue(np.all(without_rights[:, :, 13:17] == 0))

    def test_en_passant_square_is_encoded(self):
        fen = "rnbqkbnr/pppp1ppp/8/8/4pP2/8/PPPPP1PP/RNBQKBNR b KQkq f3 0 2"
        encoded = features.board_to_features(fen).reshape(8, 8, features.PLANES)
        row = 7 - chess.square_rank(chess.F3)
        col = chess.square_file(chess.F3)
        self.assertEqual(encoded[row, col, 17], 1.0)
        self.assertEqual(float(np.sum(encoded[:, :, 17])), 1.0)


class DataPipelineTests(unittest.TestCase):
    def test_canonical_fen_removes_move_counters(self):
        first = "8/8/8/8/8/8/4K3/7k w - - 17 48"
        second = "8/8/8/8/8/8/4K3/7k w - - 0 1"
        self.assertEqual(fen_utils.canonical_fen(first), fen_utils.canonical_fen(second))

    def test_stockfish_analysis_creates_policy_target(self):
        class FakeEngine:
            def analyse(self, board, limit, multipv):
                return [
                    {
                        "score": chess.engine.PovScore(chess.engine.Cp(score), chess.WHITE),
                        "pv": [chess.Move.from_uci(move)],
                    }
                    for move, score in (("e2e4", 80), ("d2d4", 50), ("g1f3", 20))
                ]

        label = stockfish_eval.analyse_position(FakeEngine(), chess.STARTING_FEN)

        self.assertEqual(label["policy_version"], policy_map.POLICY_VERSION)
        self.assertEqual(len(label["policy"]), 3)
        self.assertAlmostEqual(sum(item[1] for item in label["policy"]), 1.0)
        self.assertEqual(label["policy"][0][0], policy_map.move_to_index(chess.Move.from_uci("e2e4")))

    def test_replay_freshness_counts_only_unseen_positions(self):
        first_fen = fen_utils.canonical_fen(chess.STARTING_FEN)
        board = chess.Board()
        board.push_uci("e2e4")
        second_fen = fen_utils.canonical_fen(board.fen(en_passant="fen"))
        first_policy = [[policy_map.move_to_index(chess.Move.from_uci("e2e4")), 1.0]]
        with tempfile.TemporaryDirectory() as directory:
            replay_path = pathlib.Path(directory) / "replay.json"
            replay_path.write_text(
                json.dumps(
                    [
                        {
                            "fen": first_fen,
                            "cp": 0,
                            "policy_version": policy_map.POLICY_VERSION,
                            "policy": first_policy,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            with mock.patch.object(train, "STOCKFISH_REPLAY_BUFFER", replay_path):
                merged, novel_count = train.merge_stockfish_replay_buffer(
                    [{"fen": first_fen, "cp": 10}, {"fen": second_fen, "cp": 20}]
                )

        self.assertEqual(novel_count, 1)
        self.assertEqual({item["fen"] for item in merged}, {first_fen, second_fen})
        self.assertEqual(next(item for item in merged if item["fen"] == first_fen)["policy"], first_policy)

    def test_legacy_zero_self_play_targets_do_not_train_the_value_head(self):
        policy = [[policy_map.move_to_index(chess.Move.from_uci("e2e4")), 1.0]]
        samples = [
            {"fen": chess.STARTING_FEN, "policy_version": policy_map.POLICY_VERSION, "policy": policy, "z": 0},
            {
                "fen": chess.STARTING_FEN,
                "policy_version": policy_map.POLICY_VERSION,
                "policy": policy,
                "z": 0,
                "termination": "stalemate",
            },
            {"fen": chess.STARTING_FEN, "policy_version": policy_map.POLICY_VERSION, "policy": policy, "z": 1},
        ]
        with tempfile.TemporaryDirectory() as directory:
            buffer_path = pathlib.Path(directory) / "self-play.json"
            buffer_path.write_text(json.dumps(samples), encoding="utf-8")
            with mock.patch.object(train, "SELF_PLAY_BUFFER", buffer_path):
                _, _, _, value_weights = train.load_self_play_samples()

        self.assertEqual(value_weights, [0.0, 1.0, 1.0])
        fixed_samples = [
            {"source": "self_play", **samples[0]},
            {"source": "self_play", **samples[1]},
        ]
        _, _, _, _, fixed_value_weights = train_fixed_eval.fixed_eval_arrays(fixed_samples)
        self.assertEqual(fixed_value_weights.tolist(), [0.0, 1.0])


class SearchAndModelTests(unittest.TestCase):
    def test_terminal_value_uses_side_to_move_perspective(self):
        checkmated = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        self.assertTrue(checkmated.is_checkmate())
        self.assertEqual(self_play.terminal_value(checkmated), -1.0)

    def test_model_shapes_match_browser_contract(self):
        model = train.build_model()
        self.assertEqual(tuple(model.input_shape[1:]), (8, 8, features.PLANES))
        self.assertEqual(int(model.outputs[0].shape[-1]), policy_map.POLICY_SIZE)
        self.assertEqual(int(model.outputs[1].shape[-1]), 1)
        self.assertTrue(train.is_dual_head_model(model))

    def test_candidate_gate_fails_closed(self):
        self.assertEqual(
            train.should_accept_candidate(None, {"loss": 1.0}, resumed=True),
            (False, "candidate_validation_failed"),
        )
        self.assertEqual(
            train.should_accept_candidate({"loss": 0.9}, None, resumed=True),
            (False, "previous_validation_failed"),
        )

    def test_decisive_arena_requires_statistical_separation(self):
        self.assertLess(train_fixed_eval.wilson_lower_bound(9, 12), 0.5)
        self.assertGreater(train_fixed_eval.wilson_lower_bound(10, 12), 0.5)

    def test_arena_gate_rejects_observed_tie_even_at_old_eight_game_floor(self):
        # NN #520 met the old score and decisive-count floors exactly.
        result = {"score": 0.5, "wins": 4, "draws": 40, "losses": 4, "decisive_games": 8}
        with mock.patch.object(train_fixed_eval, "ARENA_MIN_DECISIVE_GAMES", 8):
            self.assertEqual(
                train_fixed_eval.arena_candidate_passes(result),
                (False, "candidate_arena_score_too_low"),
            )

    def test_arena_gate_rejects_small_or_missing_samples(self):
        for wins, draws, losses in ((6, 40, 2), (2, 43, 3), (0, 48, 0)):
            with self.subTest(record=(wins, draws, losses)):
                self.assertEqual(
                    train_fixed_eval.arena_candidate_passes({
                        "score": (wins + draws / 2) / 48,
                        "wins": wins, "draws": draws, "losses": losses,
                        "decisive_games": wins + losses,
                    }),
                    (False, "candidate_arena_not_decisive"),
                )
        self.assertEqual(
            train_fixed_eval.arena_candidate_passes(None),
            (False, "candidate_arena_unavailable"),
        )

    def test_arena_gate_needs_a_supported_win_not_just_positive_score(self):
        for wins, expected in ((9, (False, "candidate_arena_not_statistically_better")), (10, (True, "arena_passed"))):
            with self.subTest(wins=wins):
                self.assertEqual(
                    train_fixed_eval.arena_candidate_passes({
                        "score": (wins + 18) / 48, "wins": wins, "decisive_games": 12,
                    }),
                    expected,
                )

    def test_november_23_audit_arenas_are_not_strength_proof(self):
        for record in ((4, 42, 2), (4, 43, 1), (1, 42, 5), (2, 45, 1), (1, 46, 1)):
            wins, draws, losses = record
            with self.subTest(record=record):
                self.assertEqual(
                    train_fixed_eval.arena_candidate_passes({
                        "score": (wins + draws / 2) / 48,
                        "wins": wins, "draws": draws, "losses": losses,
                        "decisive_games": wins + losses,
                    }),
                    (False, "candidate_arena_not_decisive"),
                )

    def test_november_24_promotion_has_no_supported_arena_advantage(self):
        # NN #549 passed the old eight-decisive-game floor with 5-40-3.
        result = {"score": 25 / 48, "wins": 5, "draws": 40, "losses": 3, "decisive_games": 8}
        with mock.patch.object(train_fixed_eval, "ARENA_MIN_DECISIVE_GAMES", 8):
            self.assertEqual(
                train_fixed_eval.arena_candidate_passes(result),
                (False, "candidate_arena_not_statistically_better"),
            )
        self.assertEqual(
            train_fixed_eval.arena_candidate_passes(result),
            (False, "candidate_arena_not_decisive"),
        )

    def test_five_unanswered_wins_still_need_more_decisive_games(self):
        # Self #153 had 5-43-0, not enough games to override the sample floor.
        self.assertEqual(
            train_fixed_eval.arena_candidate_passes({
                "score": 26.5 / 48, "wins": 5, "draws": 43, "losses": 0, "decisive_games": 5,
            }),
            (False, "candidate_arena_not_decisive"),
        )

    def test_mcts_gate_rejects_top_move_accuracy_regression(self):
        baseline = {"alignment": 0.0634, "top_move_accuracy": 0.1042}
        candidate = {"alignment": 0.0650, "top_move_accuracy": 0.0833}

        self.assertEqual(
            train_fixed_eval.mcts_candidate_passes(baseline, candidate),
            (False, "candidate_mcts_top_move_accuracy_regressed"),
        )

    def test_mcts_gate_requires_alignment_gain_without_accuracy_loss(self):
        baseline = {"alignment": 0.0634, "top_move_accuracy": 0.1042}
        candidate = {"alignment": 0.0650, "top_move_accuracy": 0.1094}

        self.assertEqual(
            train_fixed_eval.mcts_candidate_passes(baseline, candidate),
            (True, "mcts_policy_improved"),
        )

    def test_nn_gate_requires_alignment_gain_without_accuracy_loss(self):
        baseline = {"alignment": 0.08, "top_move_accuracy": 0.10}
        candidate = {"alignment": 0.09, "top_move_accuracy": 0.10}

        self.assertEqual(
            train_fixed_eval.nn_candidate_passes(baseline, candidate),
            (True, "nn_policy_improved"),
        )

    def test_nn_gate_rejects_top_move_accuracy_regression(self):
        baseline = {"alignment": 0.08, "top_move_accuracy": 0.10}
        candidate = {"alignment": 0.09, "top_move_accuracy": 0.09}

        self.assertEqual(
            train_fixed_eval.nn_candidate_passes(baseline, candidate),
            (False, "candidate_nn_top_move_accuracy_regressed"),
        )

    def test_nn_gate_rejects_november_10_promotion_despite_alignment_gain(self):
        self.assertEqual(
            train_fixed_eval.nn_candidate_passes(
                {"alignment": 0.07614740028187346, "top_move_accuracy": 27 / 192},
                {"alignment": 0.07778642159155424, "top_move_accuracy": 26 / 192},
            ),
            (False, "candidate_nn_top_move_accuracy_regressed"),
        )

    def test_nn_policy_accuracy_uses_legal_stockfish_moves(self):
        expected = policy_map.move_to_index(chess.Move.from_uci("e2e4"))
        policy = [[expected, 1.0]]
        samples = [
            {
                "source": "stockfish",
                "fen": chess.STARTING_FEN,
                "policy_version": policy_map.POLICY_VERSION,
                "policy": policy,
            }
        ]

        class FixedPolicyModel:
            def predict(self, features_batch, batch_size=256, verbose=0):
                logits = np.zeros((len(features_batch), policy_map.POLICY_SIZE), dtype=np.float32)
                logits[:, expected] = 10.0
                values = np.zeros((len(features_batch), 1), dtype=np.float32)
                return [logits, values]

        result = train_fixed_eval.evaluate_nn_policy_alignment(
            FixedPolicyModel(),
            samples,
            "test",
            limit=1,
        )

        self.assertEqual(result["positions"], 1)
        self.assertEqual(result["top_move_accuracy"], 1.0)
        self.assertGreater(result["alignment"], 0.99)

    def test_batched_search_shares_model_calls_across_games(self):
        class CountingModel:
            def __init__(self):
                self.calls = 0

            def __call__(self, features_batch, training=False):
                self.calls += 1
                batch_size = len(features_batch)
                return [
                    np.zeros((batch_size, policy_map.POLICY_SIZE), dtype=np.float32),
                    np.zeros((batch_size, 1), dtype=np.float32),
                ]

        model = CountingModel()
        boards = [chess.Board(), chess.Board()]
        policies = self_play.run_search_batch(model, boards, searches=3, add_noise=False)

        self.assertEqual(model.calls, 4)
        self.assertEqual(len(policies), 2)
        for board, policy in zip(boards, policies):
            legal_indices = {policy_map.move_to_index(move) for move in board.legal_moves}
            self.assertEqual(set(policy), legal_indices)
            self.assertAlmostEqual(sum(policy.values()), 1.0)

    def test_arena_pairs_balanced_positions_and_reports_decisive_games(self):
        start_fens = [chess.STARTING_FEN, "8/8/8/3k4/8/4K3/8/8 w - - 0 1"]
        with mock.patch.object(self_play, "play_arena_game", side_effect=[1.0, 0.0, 0.5, 1.0]) as play:
            result = self_play.arena_score(
                object(),
                object(),
                games=4,
                searches=8,
                start_fens=start_fens,
            )

        self.assertEqual(result["wins"], 2)
        self.assertEqual(result["draws"], 1)
        self.assertEqual(result["losses"], 1)
        self.assertEqual(result["decisive_games"], 3)
        self.assertEqual(play.call_args_list[0].kwargs["start_fen"], start_fens[0])
        self.assertEqual(play.call_args_list[1].kwargs["start_fen"], start_fens[0])
        self.assertTrue(play.call_args_list[0].args[2])
        self.assertFalse(play.call_args_list[1].args[2])

    def test_arena_positions_mix_balanced_and_conversion_tests(self):
        conversion_fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
        samples = [
            {"source": "stockfish", "fen": chess.STARTING_FEN, "cp": 20},
            {
                "source": "stockfish",
                "fen": conversion_fen,
                "cp": 500,
            },
            {
                "source": "stockfish",
                "fen": conversion_fen.replace("0 2", "1 3"),
                "cp": 500,
            },
            {
                "source": "stockfish",
                "fen": "rnbqkbnr/pppp1ppp/8/8/4p3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 2",
                "cp": 5000,
            },
        ]

        with (
            mock.patch.object(train_fixed_eval, "ARENA_BALANCED_FRACTION", 0.5),
            mock.patch.object(train_fixed_eval, "ARENA_MIN_CONVERSION_CP", 200),
            mock.patch.object(train_fixed_eval, "ARENA_MAX_START_CP", 800),
        ):
            selected = train_fixed_eval.balanced_arena_fens(samples, 4)

        self.assertEqual(len(selected), 2)
        self.assertEqual(set(selected), {chess.STARTING_FEN, fen_utils.canonical_fen(conversion_fen)})

    def test_self_play_start_selector_mixes_initial_and_balanced_positions(self):
        start_fens = ["8/8/8/3k4/8/4K3/8/8 w - - 0 1"]
        with mock.patch.object(self_play, "START_POSITION_FRACTION", 0.5):
            selected = [
                self_play.board_for_self_play_game(index, start_fens).fen() != chess.STARTING_FEN
                for index in range(100)
            ]

        self.assertGreaterEqual(sum(selected), 45)
        self.assertLessEqual(sum(selected), 55)


if __name__ == "__main__":
    unittest.main()
