import numpy as np
import streamlit as st

from common import ROLE_COLORS, ROLE_INFO, ROLES, load_all, load_players, role_minutes_share, team_table

st.set_page_config(page_title="NBA Player Roles", page_icon="🏀", layout="wide")
st.title("🏀 Beyond Positions: What Roles Really Exist in Today's NBA?")
st.markdown(
    "Guard, forward and center no longer describe how NBA players actually play. Nikola Jokić is a center who runs "
    "the offense; many guards never dribble. This project uses **NBA player-tracking data** (how players get their "
    "shots, how long they hold the ball, how they pass, rebound and defend) to answer three questions, starting with "
    "the **2025-26 season** and going back to **2015-16**:"
)
st.markdown(
    "1. **What roles exist?** Let the data group players by *how* they play, not by listed position.\n"
    "2. **How has the role mix changed** over the last 11 seasons?\n"
    "3. **Does a team's role mix predict winning**, and who are the players no role describes?"
)

q = load_players()
share = role_minutes_share()
latest, first = share.index.max(), share.index.min()
bigs = ["Rim Runners", "Stretch Bigs", "Hub Bigs"]
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Seasons ({latest} back to {first})", f"{q['season'].nunique()}")
c2.metric("Player-seasons with 500+ minutes", f"{len(q):,}")
c3.metric("Tracking & box-score stats per player", "20")
c4.metric(f"Minutes played by big men, {latest}", f"{share.loc[latest, bigs].sum():.0f}%",
          f"{share.loc[latest, bigs].sum() - share.loc[first, bigs].sum():+.0f} pts vs {first}", delta_color="off")

st.subheader("The eight roles the data found")
cols = st.columns(4)
for i, r in enumerate(ROLES):
    ex = q[(q["season"] == latest) & (q["role"] == r)].nlargest(3, "total_min")["player_name"].tolist()
    with cols[i % 4]:
        st.markdown(f"<span style='color:{ROLE_COLORS[r]};font-size:1.2em'>●</span> **{r}**", unsafe_allow_html=True)
        st.caption(f"{ROLE_INFO[r]}  \n*{latest}: {', '.join(ex)}*")

t = team_table()
up = (share.loc[latest] - share.loc[first]).sort_values()
st.subheader("Headline findings")
st.markdown(
    f"- **The big man is shrinking.** The three big-man roles played {share.loc[first, bigs].sum():.0f}% of all minutes "
    f"in {first} and {share.loc[latest, bigs].sum():.0f}% in {latest}. The biggest drop: **{up.index[0]}** "
    f"({share.loc[first, up.index[0]]:.1f}% → {share.loc[latest, up.index[0]]:.1f}%).\n"
    f"- **The biggest gain: {up.index[-1]}** ({share.loc[first, up.index[-1]]:.1f}% → {share.loc[latest, up.index[-1]]:.1f}%).\n"
    f"- **Role mix is not destiny.** Across {len(t)} team-seasons, the share of minutes given to each role explains only a "
    "small part of team quality (see *What Wins*); how good the players are matters far more than what type they are.\n"
    "- **Some players fit no role.** The *One of a Kind* page finds the seasons farthest from every role."
)

st.subheader("How the project works")
st.markdown(
    """
| Step | Page | Course topic |
|---|---|---|
| Merge 14 NBA.com tables, fix scale and data-quality problems, build 20 per-36-minute style features | **1 · Data & Features** | Data quality, preprocessing |
| Compress the 20 features into a 2D "style map" and read what the axes mean | **2 · Style Map** | Dimension reduction (PCA) |
| Group player-seasons into roles and choose the number of roles | **3 · Roles** | Clustering (k-means, model selection) |
| Track each role's share of minutes from 2025-26 back to 2015-16 | **4 · Role Evolution** | Clustering results over time |
| Find the most similar players to anyone, in any season | **5 · Player Comps** | Similarity search |
| Test whether a team's role mix predicts its net rating | **6 · What Wins** | Regression (ridge, cross-validation) |
| Find the players no role describes | **7 · One of a Kind** | Anomaly detection |
"""
)
st.caption(
    "Data: NBA.com regular-season stats (LeagueDashPlayerStats and LeagueDashPtStats endpoints, via the nba_api client), "
    "collected in the public GitHub repository gamerOZZY/StatToStars_ML. "
    f"{len(load_all()):,} player-seasons in total; {len(q):,} with 500+ minutes are analysed."
)
