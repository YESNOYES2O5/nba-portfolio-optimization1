# NBA Portfolio Optimization and On/Off Chemistry

Can Modern Portfolio Theory (Markowitz) build a better NBA roster, and do players change based on who's on the floor? Tested on the 2023-24 Oklahoma City Thunder (10 players; 82 games for the portfolio analysis, 81 for the on/off analysis because one game's rotation data was unusable).

**[Interactive demo](https://yesnoyes2o5.github.io/nba-portfolio-optimization1/)** |

## Findings
- On the training window of the 70/30 split, mean-variance optimization scored about 8% higher return per unit of risk than the coach’s actual minutes (5.16 vs 4.79), but on unseen games it lost to equal weighting and actual minutes at all four chronological splits, consistent with estimation error from only 40-65 training games.
- A player's production depends on who is on the floor, mostly through shot sharing: Shai Gilgeous-Alexander uses 6-9 fewer possessions per 36 minutes with other starters on, and his Game Score falls by about the same amount.
- Five-man lineup effects could not be measured in one season: of 617 lineups only one played 200+ minutes, and pair terms did not consistently improve predictions on held-out games. With one season of data, lineup and pair effects beyond individual player contributions could not be distinguished from noise.

## Data
Official NBA stats via `nba_api`: 2023-24 regular-season game logs, game rotations, and play-by-play for the Thunder, saved as CSV files in this repo.

## Structure
| Path | Layer |
|---|---|
| `mpt/` | Generic Modern Portfolio Theory toolkit: moments, optimizer, frontier, backtest, with/without analysis, ridge, bootstrap, tables and charts. Knows nothing about basketball. |
| `nba/` | Basketball data loading, cleaning, Game Score. |
| `run_thunder.py`, `notebooks/` | Wiring: the portfolio pipeline and the two analysis notebooks. |
| `tests/` | `pytest` checks for the generic layer. |
| `docs/index.html` | Interactive explainer (the live demo above). |
| `docs/LEARN.md` | How the code reads, and Git basics. |

To study something else (another team, or stocks), write a new data layer and wiring file; leave `mpt/` alone.

## Run
`pip install -r requirements.txt`, then `pytest` and `python run_thunder.py`. If the NBA site blocks you, the CSVs in `data/` are enough.

## Notes
Built as an exploratory project with help from Claude, which helped with the code and suggested some of the methods (the slice-based on/off analysis and ridge adjustment). I defined the question and the on/off extension, chose the metric and backtest design, ran and checked every step against official NBA data, and wrote the conclusions. Limitations: Game Score ignores defense; one team and one season is a small sample; the on/off results are descriptive, not causal.
