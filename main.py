"""Tkinter interface. Run: python main.py"""
import tkinter as tk
from tkinter import messagebox

from ai_model import TicTacToeAI
from game import AI, EMPTY, HUMAN, Game, winning_line

BG, PANEL, CELL, HOVER = "#141a2e", "#1f2744", "#28325a", "#34406f"
TEXT, MUTED, X_COLOR, O_COLOR, WIN = "#f4f6ff", "#9aa5ce", "#ff6b6b", "#3dd6c6", "#ffd166"
SIZE, GAP = 112, 10


class App:
    def __init__(self, root, ai):
        self.root, self.ai, self.game, self.pending = root, ai, Game(), None
        root.title("Tic-Tac-Toe AI: Human vs Machine")
        root.configure(bg=BG, padx=28, pady=10)
        root.resizable(False, False)
        self.label(root, "Tic-Tac-Toe AI", 24, TEXT).pack()
        self.label(root, "Human vs Machine (supervised learning)", 11, MUTED).pack()

        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x", pady=12)
        self.score_labels = {}
        for col, (key, name, color) in enumerate(
                [(HUMAN, "You (X)", X_COLOR), ("draw", "Draws", WIN), (AI, "AI (O)", O_COLOR)]):
            box = tk.Frame(bar, bg=PANEL, pady=6)
            box.grid(row=0, column=col, sticky="ew", padx=4)
            bar.columnconfigure(col, weight=1, uniform="score")
            self.label(box, name, 11, MUTED, PANEL).pack()
            self.score_labels[key] = self.label(box, "0", 22, color, PANEL)
            self.score_labels[key].pack()

        self.status = self.label(root, "", 15, TEXT)
        self.status.pack(pady=(0, 8))
        side = SIZE * 3 + GAP * 2
        self.canvas = tk.Canvas(root, width=side, height=side, bg=BG,
                                highlightthickness=0, cursor="hand2")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Motion>", lambda e: self.draw(self.cell_at(e)))
        self.canvas.bind("<Leave>", lambda e: self.draw())

        self.info = self.label(root, "", 10, MUTED)
        self.info.pack(pady=8)
        buttons = tk.Frame(root, bg=BG)
        buttons.pack()
        for text, command in (("Restart round", self.restart), ("New game", self.new_game)):
            tk.Button(buttons, text=text, command=command, font=("Segoe UI", 11, "bold"),
                      bg=PANEL, fg=TEXT, activebackground=HOVER, activeforeground=TEXT,
                      relief="flat", padx=18, pady=7, cursor="hand2").pack(side="left", padx=6)
        self.refresh()

    def label(self, parent, text, size, fg, bg=BG):
        return tk.Label(parent, text=text, font=("Segoe UI", size, "bold"), fg=fg, bg=bg)

    def cell_at(self, event):
        col, row = event.x // (SIZE + GAP), event.y // (SIZE + GAP)
        return row * 3 + col if 0 <= row < 3 and 0 <= col < 3 else None

    def draw(self, hover=None):
        self.canvas.delete("all")
        line = winning_line(self.game.board) or ()
        for i, mark in enumerate(self.game.board):
            x, y = (i % 3) * (SIZE + GAP), (i // 3) * (SIZE + GAP)
            active = i == hover and mark == EMPTY and self.game.turn == HUMAN \
                and not self.game.winner
            self.canvas.create_rectangle(x, y, x + SIZE, y + SIZE,
                                         fill=HOVER if active else CELL,
                                         outline=WIN if i in line else CELL, width=4)
            a, b = 30, SIZE - 30
            if mark == HUMAN:
                for x1, x2 in ((a, b), (b, a)):
                    self.canvas.create_line(x + x1, y + a, x + x2, y + b, width=14,
                                            fill=X_COLOR, capstyle="round")
            elif mark == AI:
                self.canvas.create_oval(x + a - 3, y + a - 3, x + b + 3, y + b + 3,
                                        outline=O_COLOR, width=13)

    def refresh(self):
        for key, label in self.score_labels.items():
            label.config(text=str(self.game.scores[key]))
        winner = self.game.winner
        if winner:
            text = {HUMAN: "You win!", AI: "AI wins!", "draw": "It's a draw."}[winner]
        else:
            text = "Your turn (X)" if self.game.turn == HUMAN else "AI is thinking (O)..."
        self.status.config(text=text)
        self.draw()

    def click(self, event):
        index = self.cell_at(event)
        if index is None or self.game.turn != HUMAN or not self.game.move(index):
            return
        self.refresh()
        if not self.game.winner:
            self.pending = self.root.after(450, self.ai_move)

    def ai_move(self):
        self.pending = None
        probs = self.ai.probabilities(self.game.board)
        move = self.ai.choose_move(self.game.board)
        self.game.move(move)
        message = f"ML model chose square {move + 1} with probability {probs[move]:.1%}"
        self.info.config(text=message)
        print(message, "| all 9:", [round(float(p), 3) for p in probs])
        self.refresh()

    def cancel_pending(self):
        if self.pending:
            self.root.after_cancel(self.pending)
            self.pending = None

    def restart(self):
        self.cancel_pending()
        self.game.restart()
        self.info.config(text="")
        self.refresh()

    def new_game(self):
        self.cancel_pending()
        self.game.new_game()
        self.info.config(text="")
        self.refresh()


def main():
    root = tk.Tk()
    try:
        ai = TicTacToeAI()
    except Exception as error:  # missing, damaged or incompatible model file
        root.withdraw()
        messagebox.showerror("Cannot load the AI model",
                             f"{error}\n\nRetrain with: python train_model.py")
        raise SystemExit(1)
    App(root, ai)
    root.mainloop()


if __name__ == "__main__":
    main()
