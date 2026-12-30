"""Layer 2a: get and clean NBA game logs."""
import pandas as pd
from nba_api.stats.static import teams
from nba_api.stats.endpoints import playergamelogs

COLS = ["PLAYER_NAME", "PLAYER_ID", "GAME_ID", "GAME_DATE", "MIN", "PTS", "FGM", "FGA", "FTM", "FTA",
        "OREB", "DREB", "STL", "AST", "BLK", "PF", "TOV"]


def load_team_logs(team_name, season="2023-24"):
    team_id = teams.find_teams_by_full_name(team_name)[0]["id"]
    logs = playergamelogs.PlayerGameLogs(season_nullable=season, season_type_nullable="Regular Season",
                                         team_id_nullable=team_id, timeout=120)
    df = logs.get_data_frames()[0][COLS].copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    return df.sort_values("GAME_DATE")


def clean(df, min_minutes=10, min_games=40):
    """Drop garbage-time games, then players with too few games. Missed games stay missing, never zero."""
    df = df[df["MIN"] >= min_minutes]
    counts = df.groupby("PLAYER_NAME")["GAME_ID"].count()
    return df[df["PLAYER_NAME"].isin(counts[counts >= min_games].index)]
