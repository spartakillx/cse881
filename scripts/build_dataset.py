"""Build data/player_seasons.csv from the raw NBA.com stats tables in data/raw/.

Run from the repository root:  python scripts/build_dataset.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "player_seasons.csv"
MIN_TOTAL_MINUTES = 500

TRACKING = {
    "drives": ["DRIVES"],
    "catchshoot": ["CATCH_SHOOT_FGA"],
    "pullupshot": ["PULL_UP_FGA"],
    "possessions": ["TOUCHES", "TIME_OF_POSS", "AVG_SEC_PER_TOUCH", "AVG_DRIB_PER_TOUCH", "PAINT_TOUCHES",
                    "POST_TOUCHES", "ELBOW_TOUCHES"],
    "passing": ["PASSES_MADE", "POTENTIAL_AST"],
    "defense": ["DEF_RIM_FGA"],
    "speeddistance": ["AVG_SPEED"],
}


def load_season(season):
    base = pd.read_csv(RAW / "league_dash_player_stats" / "base" / f"season_{season}.csv")
    adv = pd.read_csv(RAW / "league_dash_player_stats" / "advanced" / f"season_{season}.csv")
    df = base[["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "TEAM_COUNT", "AGE", "GP", "W", "L", "MIN", "PTS",
               "REB", "AST", "STL", "BLK", "TOV", "FGA", "FG3A", "FTA", "PLUS_MINUS"]]
    df = df.merge(adv[["PLAYER_ID", "USG_PCT", "TS_PCT", "AST_PCT", "OREB_PCT", "DREB_PCT", "NET_RATING",
                       "OFF_RATING", "DEF_RATING", "PIE", "POSS"]], on="PLAYER_ID", how="left")
    n_before = len(df)
    for table, cols in TRACKING.items():
        t = pd.read_csv(RAW / "league_dash_pt_stats" / f"season_{season}" / f"{table}.csv")
        df = df.merge(t[["PLAYER_ID"] + cols], on="PLAYER_ID", how="inner")
    df.insert(0, "season", season)
    df.insert(1, "season_end", int(season[:4]) + 1)
    return df, n_before - len(df)


def main():
    seasons = sorted({p.stem.replace("season_", "") for p in (RAW / "league_dash_player_stats" / "base").glob("*.csv")},
                     reverse=True)
    parts, dropped = [], 0
    for s in seasons:
        d, n = load_season(s)
        parts.append(d)
        dropped += n
    df = pd.concat(parts, ignore_index=True)
    df.columns = [c.lower() for c in df.columns]

    per36 = 36 / df["min"].replace(0, np.nan)
    feats = pd.DataFrame({
        "drives_36": df["drives"] * per36,
        "catch_shoot_fga_36": df["catch_shoot_fga"] * per36,
        "pull_up_fga_36": df["pull_up_fga"] * per36,
        "touches_36": df["touches"] * per36,
        "paint_touches_36": df["paint_touches"] * per36,
        "post_touches_36": df["post_touches"] * per36,
        "elbow_touches_36": df["elbow_touches"] * per36,
        "ball_time_share": df["time_of_poss"] / df["min"],
        "sec_per_touch": df["avg_sec_per_touch"],
        "drib_per_touch": df["avg_drib_per_touch"],
        "passes_36": df["passes_made"] * per36,
        "potential_ast_36": df["potential_ast"] * per36,
        "three_rate": df["fg3a"] / df["fga"].replace(0, np.nan),
        "ft_rate": df["fta"] / df["fga"].replace(0, np.nan),
        "rim_contests_36": df["def_rim_fga"] * per36,
        "blk_36": df["blk"] * per36,
        "stl_36": df["stl"] * per36,
        "pts_36": df["pts"] * per36,
        "reb_36": df["reb"] * per36,
        "ast_36": df["ast"] * per36,
    })
    df = pd.concat([df, feats], axis=1)
    df["total_min"] = df["gp"] * df["min"]
    df["qualified"] = df["total_min"] >= MIN_TOTAL_MINUTES
    df = df.sort_values(["season_end", "total_min"], ascending=[False, False]).reset_index(drop=True)
    df.round(4).to_csv(OUT, index=False)
    print(f"{len(df):,} player-seasons ({df['qualified'].sum():,} with {MIN_TOTAL_MINUTES}+ minutes); "
          f"{dropped} rows had no tracking data and were dropped. Seasons: {seasons[0]} back to {seasons[-1]}.")


if __name__ == "__main__":
    main()
