"""Features, model loading and move prediction. No Minimax in this file."""
from pathlib import Path

import joblib
import numpy as np

from game import AI, EMPTY, HUMAN, WIN_LINES, legal_moves

MODEL_PATH = Path(__file__).parent / "models" / "tic_tac_toe_model.pkl"
VALUE = {EMPTY: 0, HUMAN: -1, AI: 1}


def make_features(boards):
    """boards: (n, 9) array of -1/0/1. Adds cell flags and line patterns."""
    boards = np.asarray(boards)
    parts = [(boards == v).astype(float) for v in (-1, 0, 1)]
    for line in WIN_LINES:
        total = boards[:, list(line)].sum(axis=1)
        filled = np.abs(boards[:, list(line)]).sum(axis=1)
        # two O + empty (can win), two X + empty (must block), one-mark lines
        for s, f in ((2, 2), (-2, 2), (1, 1), (-1, 1)):
            parts.append(((total == s) & (filled == f)).astype(float)[:, None])
    return np.hstack(parts)


class TicTacToeAI:
    def __init__(self, path=MODEL_PATH):
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Model file not found: {path}\nRun:  python dataset_generator.py\n"
                "then: python train_model.py")
        self.model = joblib.load(path)

    def probabilities(self, board):
        features = make_features([[VALUE[c] for c in board]])
        probs = np.zeros(9)
        probs[self.model.classes_] = self.model.predict_proba(features)[0]
        return probs

    def choose_move(self, board):
        """Highest-probability LEGAL move, so occupied cells are never chosen."""
        legal = legal_moves(board)
        if not legal:
            raise ValueError("No empty cells left.")
        probs = self.probabilities(board)
        return max(legal, key=lambda i: probs[i])
