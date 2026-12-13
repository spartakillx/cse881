from pathlib import Path

import numpy as np
import pandas as pd
import plotly.io as pio
import streamlit as st

from features import LABELS, ROLE_FEATURES, standardize

DATA = Path(__file__).parent / "data"

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DIVERGING = ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#c22b2c"]

ROLES = ["Primary Creators", "Shot-Making Wings", "Connector Guards", "Spot-Up Shooters",
         "Defensive Role Wings", "Stretch Bigs", "Hub Bigs", "Rim Runners"]
ROLE_COLORS = dict(zip(ROLES, PALETTE))
ROLE_INFO = {
    "Primary Creators": "Run the offense: the ball is in their hands most, lots of drives and pull-up jumpers, high usage and assists.",
    "Shot-Making Wings": "Secondary scorers who create their own shot, often off the dribble, without running the offense full-time.",
    "Connector Guards": "Guards and wings who keep the ball moving: high passing and assist rates, active hands, moderate scoring.",
    "Spot-Up Shooters": "Floor spacers: most of their shots are catch-and-shoot threes, low usage, few dribbles.",
    "Defensive Role Wings": "Low-usage wings and forwards valued for defense and activity rather than shot creation.",
    "Stretch Bigs": "Bigs who rebound and protect the rim but also take spot-up jumpers away from the basket.",
    "Hub Bigs": "Bigs the offense runs through: post and elbow touches, lots of passing, high usage.",
    "Rim Runners": "Traditional centers: almost no threes, live in the paint, rebound and contest shots at the rim.",
}

pio.templates["nba"] = pio.templates["plotly_white"]
pio.templates["nba"].layout.colorway = PALETTE
pio.templates["nba"].layout.font = dict(family="Inter, Segoe UI, sans-serif", size=13)
pio.templates["nba"].layout.margin = dict(l=40, r=20, t=50, b=40)
pio.templates.default = "nba"


def setup(title, topics):
    st.set_page_config(page_title=f"{title} · NBA Player Roles", page_icon="🏀", layout="wide")
    st.title(title)
    st.caption(f"Course topics: {topics}")


@st.cache_data
def load_all():
    return pd.read_csv(DATA / "player_seasons.csv")


@st.cache_data
def load_players():
    """Qualified player-seasons (500+ minutes) with role, standardized features attached."""
    df = load_all()
    q = df[df["qualified"]].reset_index(drop=True)
    roles = pd.read_csv(DATA / "roles.csv")
    q = q.merge(roles, on=["player_id", "season"], how="left")
    z = standardize(q).add_prefix("z_")
    q = pd.concat([q, z], axis=1)
    q["label"] = q["player_name"] + " (" + q["season"] + ")"
    return q


@st.cache_data
def load_centers():
    return pd.read_csv(DATA / "role_centers.csv", index_col="role").loc[ROLES]


@st.cache_data
def load_model_selection():
    return pd.read_csv(DATA / "model_selection.csv")


def seasons_desc(df):
    return sorted(df["season"].unique(), reverse=True)


def season_picker(df, key, label="Season", sidebar=True):
    where = st.sidebar if sidebar else st
    return where.selectbox(label, seasons_desc(df), index=0, key=key)


def zmatrix(df):
    return df[[f"z_{f}" for f in ROLE_FEATURES]].values


def takeaway(text):
    st.info(text, icon="💡")


def fmt_label(f):
    return LABELS.get(f, f)


@st.cache_data
def role_minutes_share():
    q = load_players()
    t = q.pivot_table(index="season", columns="role", values="total_min", aggfunc="sum", fill_value=0)
    return (t.div(t.sum(axis=1), axis=0)[ROLES] * 100).sort_index(ascending=False)


@st.cache_data
def team_table():
    """One row per team-season: team net rating (minutes-weighted player net rating),
    approximate win %, and the share of minutes played by each role.
    Only players who spent the whole season with one team are used."""
    allp = load_all()
    single = allp[allp["team_count"] == 1]
    rows = []
    for (season, team), g in single.groupby(["season", "team_abbreviation"]):
        top = g.loc[g["gp"].idxmax()]
        rows.append(dict(season=season, team=team,
                         net=np.average(g["net_rating"], weights=g["total_min"]),
                         win_pct=top["w"] / (top["w"] + top["l"]),
                         ts=np.average(g["ts_pct"], weights=g["total_min"]),
                         age=np.average(g["age"], weights=g["total_min"])))
    t = pd.DataFrame(rows).set_index(["season", "team"])
    q = load_players()
    q = q[q["team_count"] == 1]
    mix = q.pivot_table(index=["season", "team_abbreviation"], columns="role", values="total_min",
                        aggfunc="sum", fill_value=0)
    mix = mix.div(mix.sum(axis=1), axis=0)[ROLES] * 100
    mix.index.names = ["season", "team"]
    return t.join(mix, how="inner").reset_index()
