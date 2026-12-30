"""Layer 3: wire NBA data into the generic MPT toolkit. To study something else, change this file only."""
from pathlib import Path
import pandas as pd
from mpt import core
from nba import data, metrics

RAW = Path("data/thunder_gamelogs_raw_2023_24.csv")      # cached download, so the NBA site is only hit once
if RAW.exists():
    raw = pd.read_csv(RAW, dtype={"GAME_ID": str}, parse_dates=["GAME_DATE"]).sort_values("GAME_DATE")
else:
    raw = data.load_team_logs("Oklahoma City Thunder")
    RAW.parent.mkdir(exist_ok=True)
    raw.to_csv(RAW, index=False)

df = data.clean(raw)
returns = metrics.returns_table(df)


def actual_minutes(train):
    m = df[df.GAME_DATE <= train.index[-1]].groupby("PLAYER_NAME")["MIN"].sum()
    return (m / m.sum()).reindex(train.columns).values


strategies = {
    "Markowitz": lambda tr: core.max_sharpe(*core.moments(tr)),
    "Min variance": lambda tr: core.min_variance(core.moments(tr)[1]),
    "Top 5 by mean": lambda tr: core.top_n(core.moments(tr)[0], 5),
    "Actual minutes": actual_minutes,
    "Equal": lambda tr: core.equal_weight(tr.shape[1]),
}

for frac in (0.5, 0.6, 0.7, 0.8):
    print(f"\nTrain fraction {frac}")
    print(core.backtest(returns, strategies, frac))
