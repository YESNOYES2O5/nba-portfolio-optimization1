# NBA Portfolio Optimization and On/Off Chemistry
Can Modern Portfolio Theory (Markowitz) build a better NBA roster, and do players change with who is on the floor? Tested on the 2023-24 Oklahoma City Thunder (10 players, 81-82 games).

## Findings
- Mean-variance optimization improved in-sample return/risk by about 8% but lost to equal weighting and actual minutes on unseen games at all four chronological splits, consistent with estimation error from 40-65 games.
- A player's production depends on who is on the floor, mostly through shot sharing: Shai Gilgeous-Alexander uses 6-9 fewer possessions per 36 minutes with other starters on, and his Game Score falls by about the same amount.
- Five-man chemistry could not be measured in one season: of 617 lineups only one played 200+ minutes, and pair terms did not consistently improve predictions on held-out games.

## Structure
| Path | Layer |
|---|---|
| `mpt/` | Generic Modern Portfolio Theory toolkit: moments, optimizer, frontier, backtest, with/without analysis, ridge, bootstrap, tables and charts. Knows nothing about basketball. |
| `nba/` | Basketball data loading, cleaning, Game Score. |
| `run_thunder.py`, `notebooks/` | Wiring: the portfolio pipeline and the two analysis notebooks. |
| `tests/` | `pytest` checks for the generic layer. |
| `docs/index.html` | Interactive explainer (enable GitHub Pages: Settings > Pages > main /docs). |
| `docs/LEARN.md` | How the code reads, and Git basics. |

To study something else (another team, or stocks), write a new data layer and wiring file; leave `mpt/` alone.

## Run
`pip install -r requirements.txt`, then `pytest` and `python run_thunder.py`. If the NBA site blocks you, the CSVs in `data/` are enough.

## Notes
Built as an exploratory sports analytics project. Claude was used as an AI coding assistant for syntax, debugging, and concept explanations, while all analytical decisions, data validation, and final interpretations were designed and written by me. Game Score ignores defence; one team and one season is a small sample, and the on/off results are descriptive, not causal.
