"""Run from the project folder:  python -m unittest discover -s tests -v"""
import random
import tkinter as tk
import unittest
from types import SimpleNamespace

import pandas as pd

from ai_model import TicTacToeAI
from dataset_generator import CSV_PATH, positions
from game import AI, HUMAN, WIN_LINES, Game, legal_moves, result
from main import GAP, SIZE, App


def click(app, i):
    step = SIZE + GAP
    app.click(SimpleNamespace(x=(i % 3) * step + 60, y=(i // 3) * step + 60))


class TestData(unittest.TestCase):
    def test_dataset(self):
        data = pd.read_csv(CSV_PATH)
        self.assertEqual(len(data), len(positions()))
        for _, row in data.iterrows():
            self.assertEqual(row[f"c{row.best_move}"], 0)


class TestRules(unittest.TestCase):
    def test_all_wins(self):
        for line in WIN_LINES:
            board = [HUMAN if i in line else " " for i in range(9)]
            self.assertEqual(result(board), HUMAN)

    def test_draw(self):
        self.assertEqual(result(list("XOXXOOOXX")), "draw")

    def test_occupied_and_scores(self):
        game = Game()
        self.assertTrue(game.move(0))
        self.assertFalse(game.move(0))
        for i in (3, 1, 4, 2):
            game.move(i)
        self.assertEqual(game.scores[HUMAN], 1)
        game.restart()
        self.assertEqual(game.scores[HUMAN], 1)
        game.new_game()
        self.assertEqual(game.scores[HUMAN], 0)


class TestAI(unittest.TestCase):
    def test_every_move_is_legal(self):
        ai = TicTacToeAI()
        for board in positions():
            self.assertIn(ai.choose_move(list(board)), legal_moves(list(board)))

    def test_fallback_when_top_choice_occupied(self):
        ai = TicTacToeAI()
        ai.probabilities = lambda board: [.9, .06, .04, 0, 0, 0, 0, 0, 0]
        self.assertEqual(ai.choose_move(list("X        ")), 1)

    def test_missing_model(self):
        with self.assertRaisesRegex(FileNotFoundError, "train_model"):
            TicTacToeAI("no_such_file.pkl")


class TestGUI(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.app = App(self.root, TicTacToeAI())

    def tearDown(self):
        self.app.cancel_pending()
        self.root.destroy()

    def test_human_then_ai_move_and_restart(self):
        click(self.app, 0)
        self.app.cancel_pending()
        self.app.ai_move()
        self.assertEqual(self.app.game.board.count(HUMAN), 1)
        self.assertEqual(self.app.game.board.count(AI), 1)
        self.app.restart()
        self.assertEqual(self.app.game.board, [" "] * 9)

    def test_many_full_games_update_scores(self):
        random.seed(1)
        for _ in range(50):
            self.app.restart()
            while not self.app.game.winner:
                click(self.app, random.choice(legal_moves(self.app.game.board)))
                self.app.cancel_pending()
                if not self.app.game.winner:
                    self.app.ai_move()
        self.assertEqual(sum(self.app.game.scores.values()), 50)


if __name__ == "__main__":
    unittest.main()
