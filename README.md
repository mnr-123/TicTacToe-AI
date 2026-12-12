# Tic-Tac-Toe AI: Human vs Machine

## Introduction and problem
A Python/Tkinter game where you (X) play a bot (O). The problem: can a classifier learn good moves from labelled examples, without searching the game tree during play?

## Objectives
Generate a labelled dataset, train and honestly evaluate a classifier, and use it in a working GUI that only makes legal moves.

## Technologies
Python, scikit-learn, pandas, NumPy, Joblib, Matplotlib, Tkinter.

## Supervised learning vs Minimax
| | Minimax | Supervised model (MLP) |
|---|---|---|
| How it decides | Searches all future moves | Applies weights learned from examples |
| Learns? | No | Yes |
| Role here | Teacher: labels the dataset | Player: chooses every AI move |

In supervised learning each input (a board) has a known answer (the best move). Training adjusts the network's weights to reduce wrong answers. `ai_model.py` and `main.py` never call Minimax.

## Dataset
`dataset_generator.py` visits every reachable, unfinished board where O must move: 2,097 positions. Minimax scores each legal move, preferring quicker wins and slower losses. Ties are broken centre, corners, edges.
Columns: `c0`-`c8` (O=1, X=-1, empty=0), `best_move` (label, 0-8), `optimal_moves` (all equally good moves, used only for evaluation).

## Preprocessing and training
pandas loads the CSV and removes missing or duplicate rows. NumPy builds the features: which cells are empty/X/O, plus patterns on each of the 8 lines (two O and a gap, two X and a gap, single marks). These hand-made features encode game knowledge and help the model considerably.
The model is an `MLPClassifier` with hidden layers of 128 and 64 neurons.

## Evaluation
About 80% of positions train and 20% test. All rotations and mirror images of a board stay on the same side, which prevents leakage.

- Exact-label accuracy on unseen boards: **91.2%**
- Optimal-move rate on unseen boards: **93.3%**

Precision, recall and the confusion matrix are in `evaluation/`.

After evaluation, a final model with the same settings is trained on **all** positions and saved for the game. The test scores therefore describe the method, not this final model. The final model was checked against every possible human move sequence: **0 human wins, 368 AI wins, 153 draws**. This works partly because it has seen every position, so it is not evidence of generalisation.

## How the game works
Click a cell -> rules check for win/draw -> the board becomes features -> the model gives 9 probabilities -> occupied cells are excluded -> the best legal cell is played.

## Architecture
- `dataset_generator.py` -> CSV
- `train_model.py` -> model file and evaluation
- `ai_model.py` (features, prediction) <- `main.py` (GUI) -> `game.py` (rules, scores)

## Installation and running
See `RUN_GUIDE.md`.

## Limitations and future work
- The game is small and solved; the model can see every position in final training.
- The model is only as good as its Minimax labels and features. Only one best move is used as each label.
- You always play X and go first. Scores reset when the app closes.
- Ideas: choose who starts, difficulty levels, compare decision trees or random forests, train on raw cells only, save scores.
