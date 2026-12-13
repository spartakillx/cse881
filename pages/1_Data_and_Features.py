import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import PALETTE, load_all, load_players, setup, takeaway
from features import GROUPS, LABELS, SHIFTED, STABLE

setup("1 · Data & Features", "Data quality (L1–2), Data preprocessing (L3)")
allp = load_all()
q = load_players()

st.markdown(
    "Every season from **2025-26 back to 2015-16** comes as 14 separate NBA.com tables: base box score, advanced "
    "stats, and 12 player-tracking tables (drives, catch-and-shoot, pull-ups, touches, passing, rim defense, …). "
    "They are joined on player ID into one row per player-season."
)

tab1, tab2, tab3, tab4 = st.tabs(["Building the features", "Data-quality problems", "Filtering", "Explore the data"])

with tab1:
    st.subheader("From raw counts to style features")
    st.markdown(
        "Raw per-game numbers mostly measure **playing time**: a starter takes more of everything than a bench player. "
        "To describe *style*, counts are converted to **per 36 minutes** (e.g. drives per game ÷ minutes per game × 36), "
        "and the rest are already rates (usage %, assist %, three-point attempt rate). 20 features in three groups:"
    )
    for g, fs in GROUPS.items():
        st.markdown(f"**{g}:** " + ", ".join(LABELS[f] for f in fs))
    st.subheader("Standardization")
    st.markdown(
        "Features have very different scales (touches /36 ≈ 55, block /36 ≈ 0.5), so each is turned into a z-score "
        "before any distance-based method; otherwise the large-scale stats would dominate.\n\n"
        f"- **{len(STABLE)} stable stats** are standardized across **all seasons together**, so real league-wide trends "
        "(like more three-pointers) are kept.\n"
        f"- **{len(SHIFTED)} tracking stats** whose measurement changed in 2024-25 (see *Data-quality problems*) are "
        "standardized **within each season**, so each player is compared only with his own season's league."
    )

with tab2:
    st.subheader("1 · A break in the tracking data in 2024-25")
    feat = st.selectbox("Tracking stat", SHIFTED + ["catch_shoot_fga_36", "pull_up_fga_36", "three_rate"],
                        format_func=LABELS.get)
    med = q.groupby("season")[feat].median().reset_index()
    fig = px.line(med, x="season", y=feat, markers=True, labels={feat: f"League median: {LABELS[feat]}", "season": "Season"},
                  title=f"League median {LABELS[feat].lower()}, 2015-16 to 2025-26")
    fig.update_traces(line=dict(width=2, color=PALETTE[0]), marker=dict(size=8))
    fig.add_vrect(x0="2023-24", x1="2024-25", fillcolor="#999", opacity=0.15, line_width=0, annotation_text="break")
    st.plotly_chart(fig, width="stretch")
    a, b = med.set_index("season").loc["2023-24", feat], med.set_index("season").loc["2024-25", feat]
    takeaway(f"From 2023-24 to 2024-25 the league median changed by **{100 * (b - a) / a:+.0f}%** in one year. "
             "Style does not change that fast; the way tracking counts these events did. Comparing 2025-26 numbers "
             "directly with 2018-19 numbers would mix real change with measurement change, which is why these stats "
             "are standardized within each season.")

    st.subheader("2 · Impossible speeds in 2025-26")
    sp = allp[allp["qualified"]]
    fig = px.strip(sp, x="season", y="avg_speed", hover_name="player_name", stripmode="overlay",
                   labels={"avg_speed": "Average speed while on court (mph)", "season": "Season"},
                   category_orders={"season": sorted(sp["season"].unique())})
    fig.update_traces(marker=dict(size=5, color=PALETTE[0], opacity=0.5))
    st.plotly_chart(fig, width="stretch")
    bad = sp[sp["avg_speed"] > 6]
    st.dataframe(bad[["season", "player_name", "team_abbreviation", "gp", "min", "avg_speed"]]
                 .sort_values("avg_speed", ascending=False).head(10), hide_index=True)
    takeaway(f"{(bad['season'] == '2025-26').sum()} player-seasons in 2025-26 average over 6 mph across whole games "
             f"(up to {bad['avg_speed'].max():.1f} mph — a sprint, sustained for 30 minutes). Every earlier season stays "
             "near 4–5 mph. This is a recording error, not real data, so **speed and distance are left out** of the features.")

    st.subheader("3 · Players who changed teams")
    tc = allp["team_count"].gt(1)
    st.markdown(f"{tc.sum()} player-seasons ({100 * tc.mean():.1f}%) span two or more teams but appear as **one row** listed "
                "under the last team. For player style this is fine; for team-level analysis (page 6) these players are "
                "left out so no team gets credit for minutes played elsewhere.")

with tab3:
    st.subheader("Minimum playing time")
    cut = st.slider("Minimum total minutes in a season", 0, 1500, 500, 100)
    keep = allp["total_min"] >= cut
    c1, c2, c3 = st.columns(3)
    c1.metric("Player-seasons kept", f"{keep.sum():,} of {len(allp):,}")
    c2.metric("Share of all minutes kept", f"{100 * allp.loc[keep, 'total_min'].sum() / allp['total_min'].sum():.1f}%")
    noisy = allp[allp["total_min"] < 200]["three_rate"].std(), allp[allp["total_min"] >= 500]["three_rate"].std()
    c3.metric("Spread of 3PT rate: < 200 min vs 500+ min", f"{noisy[0]:.2f} vs {noisy[1]:.2f}")
    fig = px.scatter(allp, x="total_min", y="pull_up_fga_36", opacity=0.35, hover_name="player_name",
                     hover_data=["season"], labels={"total_min": "Total minutes in season",
                                                    "pull_up_fga_36": LABELS["pull_up_fga_36"]},
                     title="Per-36 rates are extremely noisy for players who barely played")
    fig.update_traces(marker=dict(size=6, color=PALETTE[0]))
    fig.add_vline(x=cut, line_dash="dash", line_color="#666")
    st.plotly_chart(fig, width="stretch")
    st.caption("The project uses 500 minutes: it keeps about 94% of all minutes "
               "played while dropping the tiny samples whose per-36 numbers are mostly noise.")

with tab4:
    season = st.selectbox("Season", sorted(q["season"].unique(), reverse=True))
    cols = ["player_name", "team_abbreviation", "age", "gp", "min", "pts_36", "ts_pct"] + STABLE + SHIFTED
    st.dataframe(q[q["season"] == season][cols].round(3), hide_index=True, width="stretch", height=480)
    st.download_button("Download the full feature table (CSV)", q[["season"] + cols].to_csv(index=False),
                       "nba_player_seasons_features.csv")
