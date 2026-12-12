"""Game rules only (no GUI, no ML). Board: list of 9 cells, "X", "O" or " "."""
EMPTY, HUMAN, AI = " ", "X", "O"
WIN_LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8),   # rows
             (0, 3, 6), (1, 4, 7), (2, 5, 8),   # columns
             (0, 4, 8), (2, 4, 6)]              # diagonals


def legal_moves(board):
    return [i for i, cell in enumerate(board) if cell == EMPTY]


def winning_line(board):
    for a, b, c in WIN_LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return (a, b, c)
    return None


def result(board):
    """Return "X", "O", "draw", or None if the game is still running."""
    line = winning_line(board)
    if line:
        return board[line[0]]
    return None if EMPTY in board else "draw"


class Game:
    def __init__(self):
        self.scores = {HUMAN: 0, AI: 0, "draw": 0}
        self.restart()

    def restart(self):
        """Clear the board but keep the scores."""
        self.board = [EMPTY] * 9
        self.turn = HUMAN
        self.winner = None

    def new_game(self):
        """Clear the board and the scores."""
        self.scores = dict.fromkeys(self.scores, 0)
        self.restart()

    def move(self, index):
        """Play the current turn. Returns False for an illegal move."""
        if self.winner or index not in legal_moves(self.board):
            return False
        self.board[index] = self.turn
        self.winner = result(self.board)
        if self.winner:
            self.scores[self.winner] += 1
        else:
            self.turn = AI if self.turn == HUMAN else HUMAN
        return True
