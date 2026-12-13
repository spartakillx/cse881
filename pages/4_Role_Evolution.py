import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import PALETTE, ROLE_COLORS, ROLES, load_players, role_minutes_share, setup, takeaway, team_table
from features import LABELS

setup("4 · Role Evolution", "Clustering results over time (L16), aggregation (L3)")
q = load_players()
share = role_minutes_share()
latest, first = share.index.max(), share.index.min()
chron = share.sort_index()

tab1, tab2, tab3 = st.tabs(["League role mix", "Stat trends behind it", "Team fingerprints"])

with tab1:
    st.markdown(f"Share of all regular-season minutes played by each role, {latest} back to {first}.")
    long = chron.reset_index().melt("season", var_name="role", value_name="share")
    fig = px.bar(long, x="season", y="share", color="role", color_discrete_map=ROLE_COLORS,
                 category_orders={"role": ROLES}, labels={"share": "Share of minutes (%)", "season": "Season"},
                 title="Who plays the minutes? Role mix by season")
    fig.update_traces(marker_line_color="white", marker_line_width=2)
    fig.update_layout(height=520, legend_title_text="Role", bargap=0.25)
    st.plotly_chart(fig, width="stretch")

    role = st.selectbox("Follow one role", ROLES, index=ROLES.index("Rim Runners"))
    fig = go.Figure(go.Scatter(x=chron.index, y=chron[role], mode="lines+markers",
                               line=dict(color=ROLE_COLORS[role], width=2), marker=dict(size=8), name=role))
    fig.update_layout(title=f"{role}: share of league minutes", yaxis_title="Share of minutes (%)", xaxis_title="Season",
                      yaxis_rangemode="tozero")
    st.plotly_chart(fig, width="stretch")
    ch = (share.loc[latest] - share.loc[first]).sort_values()
    tbl = pd.DataFrame({first: share.loc[first], latest: share.loc[latest], "Change (pts)": share.loc[latest] - share.loc[first]})
    st.dataframe(tbl.loc[ch.index].round(1), width="stretch")
    bigs = ["Rim Runners", "Stretch Bigs", "Hub Bigs"]
    takeaway(f"Big-man roles fell from **{share.loc[first, bigs].sum():.0f}%** of minutes in {first} to "
             f"**{share.loc[latest, bigs].sum():.0f}%** in {latest}. The largest gain was **{ch.index[-1]}** "
             f"({ch.iloc[-1]:+.1f} pts); the largest loss **{ch.index[0]}** ({ch.iloc[0]:+.1f} pts). "
             "Because the tracking stats affected by the 2024-25 measurement change are compared within each season, "
             "these shifts come from changes in how players actually play, not from the measurement break.")

with tab2:
    st.markdown("League-wide medians of stats that are measured the same way in every season.")
    stat = st.selectbox("Stat", ["three_rate", "catch_shoot_fga_36", "pull_up_fga_36", "ast_pct", "post_touches_36",
                                 "elbow_touches_36", "drib_per_touch", "usg_pct"], format_func=LABELS.get)
    w = q.groupby("season").apply(lambda g: pd.Series({
        "median": g[stat].median(), "q25": g[stat].quantile(0.25), "q75": g[stat].quantile(0.75)}), include_groups=False)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(w.index) + list(w.index[::-1]), y=list(w["q75"]) + list(w["q25"][::-1]), fill="toself",
                             fillcolor="rgba(37,125,224,0.15)", line=dict(width=0), name="Middle 50% of players"))
    fig.add_trace(go.Scatter(x=w.index, y=w["median"], mode="lines+markers", line=dict(color=PALETTE[0], width=2),
                             marker=dict(size=8), name="Median"))
    if stat == "post_touches_36":
        fig.add_vrect(x0="2023-24", x1="2024-25", fillcolor="#999", opacity=0.15, line_width=0,
                      annotation_text="tracking change")
    fig.update_layout(title=f"{LABELS[stat]}, {first} to {latest}", xaxis_title="Season", yaxis_title=LABELS[stat])
    st.plotly_chart(fig, width="stretch")
    change = w["median"].loc[latest] / w["median"].loc[first] - 1
    st.caption(f"Median {LABELS[stat].lower()}: {w['median'].loc[first]:.3g} in {first} → {w['median'].loc[latest]:.3g} "
               f"in {latest} ({100 * change:+.0f}%).")

with tab3:
    t = team_table()
    a, b = st.columns(2)
    season = a.selectbox("Season", sorted(t["season"].unique(), reverse=True))
    teams = sorted(t.loc[t["season"] == season, "team"])
    team = b.selectbox("Team", teams, index=teams.index("OKC") if "OKC" in teams else 0)
    row = t[(t["season"] == season) & (t["team"] == team)].iloc[0]
    lg = t[t["season"] == season][ROLES].mean()
    comp = pd.DataFrame({"role": ROLES * 2, "share": list(row[ROLES]) + list(lg),
                         "who": [team] * len(ROLES) + ["League average team"] * len(ROLES)})
    fig = px.bar(comp, x="share", y="role", color="who", barmode="group", orientation="h",
                 color_discrete_sequence=[PALETTE[0], "#b0b0b0"], category_orders={"role": ROLES},
                 labels={"share": "Share of team minutes (%)", "role": "", "who": ""},
                 title=f"{team} {season}: minutes by role (net rating {row['net']:+.1f}, ≈ {100 * row['win_pct']:.0f}% wins)")
    fig.update_layout(height=460)
    st.plotly_chart(fig, width="stretch")
    roster = q[(q["season"] == season) & (q["team_abbreviation"] == team) & (q["team_count"] == 1)] \
        .sort_values("total_min", ascending=False)[["player_name", "role", "min", "gp", "pts_36"]]
    st.dataframe(roster.round(1), hide_index=True, width="stretch")
    st.caption("Only players who spent the whole season with this team are counted.")
