"""Layer 2b: turn basketball stats into the 'returns' table that mpt/ expects."""


def game_score(df):
    """Hollinger's Game Score."""
    return (df.PTS + 0.4 * df.FGM - 0.7 * df.FGA - 0.4 * (df.FTA - df.FTM) + 0.7 * df.OREB
            + 0.3 * df.DREB + df.STL + 0.7 * df.AST + 0.7 * df.BLK - 0.4 * df.PF - df.TOV)


def returns_table(df):
    """Rows = game dates, columns = players, values = Game Score per 36 minutes."""
    d = df.assign(R=game_score(df) / df.MIN * 36)
    return d.pivot(index="GAME_DATE", columns="PLAYER_NAME", values="R")
