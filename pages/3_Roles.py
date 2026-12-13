import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import (DIVERGING, PALETTE, ROLE_COLORS, ROLE_INFO, ROLES, load_centers, load_model_selection,
                    load_players, season_picker, setup, takeaway)
from features import LABELS, ROLE_FEATURES

setup("3 · Roles", "Clustering (L16): k-means, choosing the number of clusters")
q = load_players()
ms = load_model_selection()
centers = load_centers()

tab1, tab2, tab3 = st.tabs(["The roles", "How many roles?", "A player's role history"])

with tab1:
    st.markdown("k-means groups all player-seasons from 2015-16 to 2025-26 at once, using the 20 standardized style features, "
                "so a role means the same thing in every season. Each cluster centre is the 'average player' of that role.")
    prof = centers.rename(columns=LABELS)
    fig = px.imshow(prof.round(1), text_auto=True, color_continuous_scale=DIVERGING, zmin=-2.5, zmax=2.5, aspect="auto",
                    title="Role profiles: average z-score of each stat (red = above league average, blue = below)", height=520)
    fig.update_xaxes(tickangle=-40)
    st.plotly_chart(fig, width="stretch")

    season = season_picker(q, "roles")
    role = st.radio("Role", ROLES, horizontal=True)
    st.markdown(f"<span style='color:{ROLE_COLORS[role]};font-size:1.3em'>●</span> **{role}** — {ROLE_INFO[role]}",
                unsafe_allow_html=True)
    d = q[(q["season"] == season) & (q["role"] == role)].copy()
    top = centers.loc[role].sort_values(ascending=False)
    c1, c2 = st.columns(2)
    c1.metric(f"Players in {season}", len(d))
    c2.metric("Share of all minutes", f"{100 * d['total_min'].sum() / q.loc[q['season'] == season, 'total_min'].sum():.1f}%")
    st.markdown("**Most distinctive stats:** " + ", ".join(f"{LABELS[f]} ({v:+.1f} SD)" for f, v in top.head(3).items()))
    d["fit"] = pd.cut(d["dist_to_center"], [0, d["dist_to_center"].quantile(0.33), d["dist_to_center"].quantile(0.67), 99],
                      labels=["Textbook", "Typical", "Borderline"])
    show = d.sort_values("total_min", ascending=False)[
        ["player_name", "team_abbreviation", "age", "gp", "min", "pts_36", "ts_pct", "usg_pct", "fit", "dist_to_center"]]
    st.dataframe(show.rename(columns={"dist_to_center": "distance to role centre", "pts_36": "pts /36"}).round(3),
                 hide_index=True, width="stretch")
    st.caption("'Textbook' players sit closest to the role centre; 'Borderline' players are farthest from it and often share traits with another role.")

with tab2:
    st.markdown(
        "k-means needs the number of roles *k* in advance. Three checks were run for k = 3 to 10 "
        "(`scripts/fit_roles.py`): **SSE** (within-cluster spread, lower is better but always falls as k grows), "
        "**silhouette** (how well separated clusters are, −1 to 1), and **stability** (agreement between runs from "
        "different random starts, measured by the adjusted Rand index)."
    )
    fig = make_subplots(rows=1, cols=3, subplot_titles=("SSE (elbow)", "Silhouette", "Stability across random starts"))
    for i, (col, color) in enumerate([("sse", PALETTE[0]), ("silhouette", PALETTE[0]), ("stability", PALETTE[0])], start=1):
        fig.add_trace(go.Scatter(x=ms["k"], y=ms[col], mode="lines+markers", line=dict(color=color, width=2),
                                 marker=dict(size=8), name=col, showlegend=False), row=1, col=i)
        fig.add_vline(x=8, line_dash="dash", line_color="#666", row=1, col=i)
    fig.update_xaxes(title_text="k")
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")
    s8 = ms.set_index("k").loc[8]
    takeaway(
        f"Silhouette is highest at small k ({ms['silhouette'].max():.2f} at k = {int(ms.loc[ms['silhouette'].idxmax(), 'k'])}) "
        "because the coarsest split (guards / wings / bigs) is the cleanest. But three groups just recreate positions. "
        f"**k = 8** gives basketball-meaningful roles and is highly stable (agreement {s8['stability']:.3f}), while "
        f"k = 7 and k = 10 are less stable ({ms.set_index('k').loc[7, 'stability']:.3f}, {ms.set_index('k').loc[10, 'stability']:.3f}). "
        f"The silhouette at k = 8 is modest ({s8['silhouette']:.2f}): playing styles form a continuum, so some players "
        "always sit between roles."
    )

with tab3:
    st.markdown("Roles are assigned season by season, so a career becomes a sequence of roles.")
    counts = q["player_name"].value_counts()
    names = sorted(counts[counts >= 3].index)
    default = names.index("Jalen Brunson") if "Jalen Brunson" in names else 0
    who = st.selectbox("Player", names, index=default)
    h = q[q["player_name"] == who].sort_values("season")
    fig = px.scatter(h, x="season", y="role", color="role", size="total_min", color_discrete_map=ROLE_COLORS,
                     category_orders={"role": ROLES[::-1]}, hover_data=["team_abbreviation", "pts_36", "usg_pct"],
                     title=f"{who}: role by season (dot size = minutes played)")
    fig.update_traces(marker=dict(line=dict(color="white", width=1)))
    fig.update_layout(showlegend=False, height=420, yaxis_title="")
    st.plotly_chart(fig, width="stretch")
    trans = q.sort_values("season").groupby("player_name")["role"].apply(list)
    pairs = pd.Series([(a, b) for seq in trans for a, b in zip(seq[:-1], seq[1:]) if a != b]).value_counts().head(8)
    st.write("Most common role changes from one of a player's seasons to his next (all players)")
    st.dataframe(pd.DataFrame({"From": [p[0] for p in pairs.index], "To": [p[1] for p in pairs.index], "Times": pairs.values}),
                 hide_index=True)
