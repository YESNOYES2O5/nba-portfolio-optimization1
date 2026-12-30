# Project context for Claude Code
Layers: mpt/ (generic portfolio and with/without math) <- nba/ (basketball data, Game Score) <- run_thunder.py and notebooks/ (wiring).
Rules:
- mpt/ never imports from nba/.
- Backtests split by date, never randomly. Missed games stay NaN, never 0.
- A scoring event's team comes from who was in that game's rotation, not from a fixed player list (players change teams).
- Run `pytest` before every commit. Small commits, one idea each, imperative messages ("Add ridge CV").
- Work on a branch, never directly on main. Re-run the notebooks before changing any published number.
Helping the learner: explain each change in plain language, one step at a time, and say what the tests prove.
