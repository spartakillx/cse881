"""Feature definitions and the standardization used everywhere in the project."""
import pandas as pd

# Stats measured the same way in every season: standardized across all seasons,
# so real league-wide trends (e.g. more three-pointers) are kept.
STABLE = ["usg_pct", "pull_up_fga_36", "catch_shoot_fga_36", "three_rate", "ft_rate", "ast_pct",
          "potential_ast_36", "passes_36", "oreb_pct", "dreb_pct", "blk_36", "stl_36",
          "elbow_touches_36", "drib_per_touch"]

# Tracking stats whose measurement changed in 2024-25: standardized within each season,
# so a player is compared only with his own season's league.
SHIFTED = ["drives_36", "touches_36", "paint_touches_36", "post_touches_36", "ball_time_share", "rim_contests_36"]

ROLE_FEATURES = STABLE + SHIFTED

LABELS = {
    "usg_pct": "Usage %", "pull_up_fga_36": "Pull-up shots /36", "catch_shoot_fga_36": "Catch & shoot shots /36",
    "three_rate": "3PT attempt rate", "ft_rate": "Free throw rate", "ast_pct": "Assist %",
    "potential_ast_36": "Potential assists /36", "passes_36": "Passes /36", "oreb_pct": "Off. rebound %",
    "dreb_pct": "Def. rebound %", "blk_36": "Blocks /36", "stl_36": "Steals /36",
    "elbow_touches_36": "Elbow touches /36", "drib_per_touch": "Dribbles per touch", "drives_36": "Drives /36",
    "touches_36": "Touches /36", "paint_touches_36": "Paint touches /36", "post_touches_36": "Post touches /36",
    "ball_time_share": "Share of minutes holding the ball", "rim_contests_36": "Rim shots contested /36",
    "pts_36": "Points /36", "reb_36": "Rebounds /36", "ast_36": "Assists /36", "ts_pct": "True shooting %",
    "net_rating": "Net rating", "pie": "Player impact estimate", "min": "Minutes / game", "gp": "Games",
    "avg_speed": "Average speed (mph)",
}

GROUPS = {
    "Scoring & shot creation": ["usg_pct", "pull_up_fga_36", "catch_shoot_fga_36", "three_rate", "ft_rate", "drives_36"],
    "Ball handling & passing": ["ast_pct", "potential_ast_36", "passes_36", "drib_per_touch", "touches_36", "ball_time_share"],
    "Inside game & defense": ["oreb_pct", "dreb_pct", "blk_36", "stl_36", "rim_contests_36", "paint_touches_36",
                              "post_touches_36", "elbow_touches_36"],
}


Z_CAP = 4.0


def standardize(df):
    """z-scores: STABLE features across all rows, SHIFTED features within each season.
    Values beyond ±Z_CAP standard deviations are capped, so a rate with a tiny denominator
    (e.g. free-throw rate for a center who takes three shots a game) cannot dominate every distance."""
    z = pd.DataFrame(index=df.index)
    for f in STABLE:
        z[f] = (df[f] - df[f].mean()) / df[f].std()
    for f in SHIFTED:
        z[f] = df.groupby("season")[f].transform(lambda s: (s - s.mean()) / s.std())
    return z[ROLE_FEATURES].clip(-Z_CAP, Z_CAP)
