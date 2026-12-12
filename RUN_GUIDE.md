# Run Guide (Windows 10/11 + VS Code)

Type all commands in the VS Code terminal, inside the `TicTacToe_AI` folder.

## Phase 1: Install Python and VS Code
1. Install **Python 3.12 (64-bit)** from https://www.python.org/downloads/windows/ . Tick **Add python.exe to PATH** and keep **tcl/tk** selected.
2. Install VS Code from https://code.visualstudio.com and add Microsoft's **Python** extension.

**Success:** `py -3.12 --version` prints `Python 3.12.x`.
**Error "py is not recognized":** reinstall Python with the launcher and PATH options, then reopen VS Code.

## Phase 2: Extract the ZIP
Right-click `TicTacToe_AI.zip` > **Extract All**.
**Success:** a normal `TicTacToe_AI` folder containing `main.py`.
**Error:** do not run files from inside the ZIP preview.

## Phase 3: Open the folder
VS Code > **File > Open Folder** > choose `TicTacToe_AI`.
**Success:** `main.py` is visible at the top level of the Explorer. If you only see another `TicTacToe_AI` folder, open that one.

## Phase 4: Open the terminal
**Terminal > New Terminal**.
**Success:** a PowerShell prompt ending in `TicTacToe_AI>`. If it does not, use `cd` with the folder's path.

## Phase 5: Virtual environment
    py -3.12 -m venv .venv
    .venv\Scripts\Activate.ps1
**Success:** `(.venv)` appears before the prompt.
**Error "running scripts is disabled":** run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`, then activate again.

## Phase 6: Install libraries (needs internet)
    python -m pip install -r requirements.txt
**Success:** ends with `Successfully installed ...`.
**Error "No matching distribution":** check `python --version` is 3.12 (64-bit). Delete `.venv` and repeat Phase 5.
**Network error:** check your internet or proxy.

## Phase 7: Generate the dataset
    python dataset_generator.py
**Success:** `Saved 2097 board positions to ...`.
**Error "No module named pandas":** activate `.venv` and repeat Phase 6.

## Phase 8: Train the model
    python train_model.py
**Success:** a report ending with `Model saved to ...` (under a minute on most laptops).
**Error "Dataset missing":** do Phase 7.
**Error "Permission denied":** close any program that has the CSV or report open.

## Phase 9: Check the evaluation and saved model
    notepad evaluation\model_evaluation.txt
    dir models
**Success:** accuracy near 0.91, `Human wins: 0`, and `tic_tac_toe_model.pkl` is listed. Small differences between computers are possible. `evaluation\confusion_matrix.png` shows the matrix.
**Error:** if files are missing, repeat Phase 8 and read the first error line.

## Phase 10: Run the game
    python main.py
**Success:** the game window opens. Click an empty square; you are X.
**"Cannot load the AI model":** run Phases 7 and 8. This also fixes library version mismatches.
**"No module named tkinter":** modify your Python installation and enable tcl/tk.

## Phase 11: Test
    python -m unittest discover -s tests -v
**Success:** `Ran 9 tests` then `OK`. Test windows may flash and move lines print; this is normal.

| Manual test | Expected result |
|---|---|
| Click an empty square | X appears, then O |
| Click an occupied square | Nothing changes |
| Finish a round | Winner or draw shown, one counter goes up |
| Restart round | Board clears, scores stay |
| New game | Board and scores clear |
| Rename the model file, then start | Clear error with training instructions (rename it back) |

## Proving the ML model is playing
1. After each AI move the window shows the model's probability, and the terminal prints all 9.
2. `main.py` and `ai_model.py` contain no Minimax and do not import the dataset generator.
3. Without the `.pkl` file the game refuses to start.
