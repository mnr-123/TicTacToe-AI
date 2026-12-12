"""Create the training data. Minimax is used HERE ONLY, to label each board."""
from functools import lru_cache
from pathlib import Path

import pandas as pd

from game import AI, EMPTY, HUMAN, legal_moves, result

CSV_PATH = Path(__file__).parent / "dataset" / "tic_tac_toe_dataset.csv"
PREFERENCE = [4, 0, 2, 6, 8, 1, 3, 5, 7]  # tie-break: centre, corners, edges
VALUE = {EMPTY: 0, HUMAN: -1, AI: 1}


def place(board, i, player):
    return board[:i] + player + board[i + 1:]


@lru_cache(maxsize=None)
def minimax(board, player):
    """Score from O's view. Faster wins and slower losses score better."""
    outcome = result(board)
    if outcome:
        empty = board.count(EMPTY)
        return {AI: 1 + empty, HUMAN: -1 - empty, "draw": 0}[outcome]
    other = HUMAN if player == AI else AI
    scores = [minimax(place(board, i, player), other) for i in legal_moves(board)]
    return max(scores) if player == AI else min(scores)


def positions():
    """Every reachable, unfinished board where it is O's turn (X starts)."""
    seen, found, stack = set(), [], [(EMPTY * 9, HUMAN)]
    while stack:
        board, player = stack.pop()
        if board in seen or result(board):
            continue
        seen.add(board)
        if player == AI:
            found.append(board)
        other = HUMAN if player == AI else AI
        stack.extend((place(board, i, player), other) for i in legal_moves(board))
    return sorted(found)


def generate():
    rows = []
    for board in positions():
        scores = {i: minimax(place(board, i, AI), HUMAN) for i in legal_moves(board)}
        best = [i for i in PREFERENCE if scores.get(i) == max(scores.values())]
        row = {f"c{i}": VALUE[cell] for i, cell in enumerate(board)}
        row.update(best_move=best[0], optimal_moves=" ".join(map(str, sorted(best))))
        rows.append(row)
    CSV_PATH.parent.mkdir(exist_ok=True)
    data = pd.DataFrame(rows)
    data.to_csv(CSV_PATH, index=False)
    return data


if __name__ == "__main__":
    print(f"Saved {len(generate())} board positions to {CSV_PATH}")
