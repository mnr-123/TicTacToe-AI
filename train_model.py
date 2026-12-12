"""Load the CSV, train, evaluate on unseen boards, save the model."""
from functools import lru_cache

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier

from ai_model import MODEL_PATH, TicTacToeAI, make_features
from dataset_generator import CSV_PATH
from game import AI, EMPTY, HUMAN, legal_moves, result

CELLS = [f"c{i}" for i in range(9)]
EVAL_DIR = MODEL_PATH.parent.parent / "evaluation"


def symmetry_key(row):
    """Same key for all rotations/mirrors of a board (prevents leakage)."""
    grid = np.array(row).reshape(3, 3)
    turns = [np.rot90(g, k) for g in (grid, np.fliplr(grid)) for k in range(4)]
    return str(min(tuple(t.ravel().tolist()) for t in turns))


def new_model():
    return MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3,
                         max_iter=1500, random_state=42)


def play_all_games(ai):
    """Try every possible human move sequence against the saved model."""
    @lru_cache(maxsize=None)
    def play(board):  # X to move -> (human wins, AI wins, draws)
        totals = np.zeros(3, dtype=int)
        for i in legal_moves(board):
            b = list(board)
            b[i] = HUMAN
            if not result(b):
                b[ai.choose_move(b)] = AI
            outcome = result(b)
            if outcome:
                totals[[HUMAN, AI, "draw"].index(outcome)] += 1
            else:
                totals += play(tuple(b))
        return totals
    return play((EMPTY,) * 9)


def main():
    if not CSV_PATH.exists():
        raise SystemExit("Dataset missing. Run: python dataset_generator.py")
    data = pd.read_csv(CSV_PATH, dtype={"optimal_moves": str})
    data = data.dropna().drop_duplicates(subset=CELLS).reset_index(drop=True)
    boards = data[CELLS].to_numpy()
    X, y = make_features(boards), data["best_move"].to_numpy()
    groups = [symmetry_key(b) for b in boards]
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(split.split(X, y, groups))

    model = new_model().fit(X[train], y[train])
    pred = model.predict(X[test])
    probs = model.predict_proba(X[test])
    probs = np.where(boards[test][:, model.classes_] == 0, probs, -1)
    legal_pred = model.classes_[probs.argmax(axis=1)]
    optimal = [str(m) in data["optimal_moves"][i].split()
               for m, i in zip(legal_pred, test)]

    # Final game model: same settings, trained on every position.
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(new_model().fit(X, y), MODEL_PATH)
    wins, losses, draws = play_all_games(TicTacToeAI())

    matrix = confusion_matrix(y[test], pred, labels=range(9))
    report = "\n".join([
        f"Positions: {len(data)}  train: {len(train)}  test: {len(test)}",
        "HELD-OUT TEST (rotations/mirrors never shared with training)",
        f"Exact-label accuracy: {accuracy_score(y[test], pred):.3f}",
        f"Optimal-move rate (legal move, any equally best): {np.mean(optimal):.3f}",
        classification_report(y[test], pred, zero_division=0),
        "Confusion matrix (rows = true cell 0-8, columns = predicted):",
        str(matrix),
        "",
        "SAVED MODEL (trained on all positions) vs every human move sequence",
        f"Human wins: {wins}  AI wins: {losses}  Draws: {draws}"])
    EVAL_DIR.mkdir(exist_ok=True)
    (EVAL_DIR / "model_evaluation.txt").write_text(report, encoding="utf-8")
    ConfusionMatrixDisplay(matrix).plot(cmap="Blues")
    plt.title("Held-out test set")
    plt.savefig(EVAL_DIR / "confusion_matrix.png", dpi=120)
    print(report, f"\nModel saved to {MODEL_PATH}", sep="\n")


if __name__ == "__main__":
    main()
