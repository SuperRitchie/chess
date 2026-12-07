"""Read-only accepted-model audit: python ml/benchmark_strength.py --positions 192 --searches 64."""
import argparse
import hashlib
import importlib.metadata
import json
import pathlib

import chess
import numpy as np
import tensorflow as tf

import train
import train_fixed_eval
from policy_map import move_to_index


def sha256(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nn_alignment(model, samples, positions):
    boards, targets = [], []
    for sample in samples:
        if sample.get("source") != "stockfish":
            continue
        board = chess.Board(sample["fen"])
        target = train.dense_policy_from_sparse(
            sample.get("policy"), fen=sample["fen"],
            policy_version=int(sample.get("policy_version", train.POLICY_VERSION)),
        )
        if float(np.sum(target)) <= 0:
            continue
        boards.append(board)
        targets.append(target)
        if len(boards) >= positions:
            break
    if len(boards) != positions:
        raise ValueError("not enough Stockfish policy positions for the requested benchmark")
    features = train.ensure_4d_board(np.stack([
        train.board_to_features(board.fen(en_passant="fen")) for board in boards
    ]).astype(np.float32))
    logits = np.asarray(model.predict(features, batch_size=256, verbose=0)[0], dtype=np.float32)
    if logits.shape != (positions, train.POLICY_SIZE):
        raise ValueError("model policy shape does not match the fixed holdout")
    alignment, hits = [], []
    for board, target, row in zip(boards, targets, logits):
        indices = np.array([move_to_index(move) for move in board.legal_moves], dtype=np.int64)
        legal = row[indices]
        if not legal.size or not np.isfinite(legal).all():
            raise ValueError("invalid legal-move logits in the fixed holdout")
        legal = legal - np.max(legal)
        probabilities = np.exp(legal)
        probabilities /= max(float(np.sum(probabilities)), 1e-7)
        alignment.append(float(np.sum(target[indices] * probabilities)))
        hits.append(int(indices[int(np.argmax(legal))]) == int(np.argmax(target)))
    return {
        "positions": len(boards), "alignment": float(np.mean(alignment)),
        "top_move_accuracy": float(np.mean(hits)),
    }


def benchmark(positions, searches):
    np.random.seed(0)
    tf.keras.utils.set_random_seed(0)
    # Do not create or replace a holdout while benchmarking an accepted artifact.
    samples = train.read_json_list(train_fixed_eval.FIXED_EVAL_SET)
    if not samples:
        raise ValueError("a committed fixed holdout is required")
    arrays = train_fixed_eval.fixed_eval_arrays(samples)
    model = tf.keras.models.load_model(train.CHECKPOINT_MODEL, compile=False)
    fixed = train_fixed_eval.evaluate_fixed_model(model, *arrays, "accepted fixed")
    nn = nn_alignment(model, samples, positions)
    old_positions, old_searches = train_fixed_eval.MCTS_EVAL_POSITIONS, train_fixed_eval.MCTS_EVAL_SEARCHES
    try:
        train_fixed_eval.MCTS_EVAL_POSITIONS = positions
        train_fixed_eval.MCTS_EVAL_SEARCHES = searches
        mcts = train_fixed_eval.evaluate_mcts_alignment(model, samples, "accepted")
    finally:
        train_fixed_eval.MCTS_EVAL_POSITIONS, train_fixed_eval.MCTS_EVAL_SEARCHES = old_positions, old_searches
    if fixed is None or mcts is None or mcts["positions"] != positions:
        raise ValueError("fixed or MCTS evaluation was incomplete")
    artifacts = [train.CHECKPOINT_MODEL, train.OUT_DIR / "model.json", *sorted(train.OUT_DIR.glob("group*.bin"))]
    return {
        "benchmark_version": 1, "seed": 0, "positions": positions, "searches": searches,
        "fixed_holdout_sha256": sha256(train_fixed_eval.FIXED_EVAL_SET),
        "fixed_neural": fixed, "nn_to_stockfish": nn, "mcts_to_stockfish": mcts,
        "runtime": {name: importlib.metadata.version(name) for name in ("tensorflow-cpu", "numpy", "keras")},
        "artifact_sha256": {str(path): sha256(path) for path in artifacts},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=int, default=192)
    parser.add_argument("--searches", type=int, default=64)
    args = parser.parse_args()
    if args.positions <= 0 or args.searches <= 0:
        parser.error("positions and searches must be positive")
    print(json.dumps(benchmark(args.positions, args.searches), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
