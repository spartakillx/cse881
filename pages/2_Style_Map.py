import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import DIVERGING, PALETTE, ROLE_COLORS, ROLES, load_players, season_picker, setup, takeaway, zmatrix
from features import LABELS, ROLE_FEATURES

setup("2 · Style Map", "Dimension reduction (L4): principal component analysis")
q = load_players()


@st.cache_data
def pca():
    X = zmatrix(load_players())
    Xc = X - X.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov(Xc, rowvar=False))
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    vecs = vecs * np.sign(vecs[np.abs(vecs).argmax(axis=0), range(len(vals))])
    return vals, vecs, Xc @ vecs


vals, vecs, scores = pca()
expl = vals / vals.sum()
q = q.assign(PC1=scores[:, 0], PC2=scores[:, 1])
load = pd.DataFrame(vecs[:, :3], index=[LABELS[f] for f in ROLE_FEATURES], columns=["PC1", "PC2", "PC3"])


def describe(pc):
    s = load[pc].sort_values()
    return f"{', '.join(s.index[-3:][::-1])} (positive) vs {', '.join(s.index[:2])} (negative)"


st.markdown(
    "PCA finds the directions along which the 20 standardized features vary most. It is computed here from scratch: "
    "take the covariance matrix of the z-scores, find its eigenvectors, and sort them by eigenvalue. "
    f"The first two components keep **{100 * expl[:2].sum():.0f}%** of the information, enough to draw every "
    "player-season on one map."
)

season = season_picker(q, "map")
role_sel = st.sidebar.multiselect("Roles to show", ROLES, ROLES)
d = q[(q["season"] == season) & q["role"].isin(role_sel)]
names = sorted(q.loc[q["season"] == season, "player_name"].unique())
default = [n for n in ["Nikola Jokić", "Stephen Curry", "Rudy Gobert"] if n in names]
hl = st.multiselect("Highlight players", names, default)

fig = px.scatter(d, x="PC1", y="PC2", color="role", hover_name="player_name",
                 hover_data={"team_abbreviation": True, "pts_36": ":.1f", "PC1": ":.2f", "PC2": ":.2f", "role": False},
                 color_discrete_map=ROLE_COLORS, category_orders={"role": ROLES}, opacity=0.75,
                 labels={"PC1": "PC1:  interior big (−)  ↔  ball-handler (+)", "PC2": "PC2:  heavy ball involvement (−)  ↔  off-ball shooter (+)"},
                 title=f"Style map, {season}: each dot is one player")
fig.update_traces(marker=dict(size=9, line=dict(color="white", width=1)))
for n in hl:
    r = q[(q["season"] == season) & (q["player_name"] == n)].iloc[0]
    fig.add_annotation(x=r["PC1"], y=r["PC2"], text=n, showarrow=True, arrowhead=0, ax=30, ay=-30,
                       font=dict(size=12, color="#191919"), bgcolor="rgba(255,255,255,0.8)")
fig.update_layout(height=620, legend_title_text="Role")
st.plotly_chart(fig, width="stretch")

a, b = st.columns(2)
with a:
    scree = pd.DataFrame({"Component": [f"PC{i + 1}" for i in range(10)], "Variance explained (%)": 100 * expl[:10]})
    fig = px.bar(scree, x="Component", y="Variance explained (%)", title="Scree plot (first 10 components)")
    fig.update_traces(marker_color=PALETTE[0])
    st.plotly_chart(fig, width="stretch")
with b:
    fig = px.imshow(load[["PC1", "PC2"]].round(2), text_auto=True, color_continuous_scale=DIVERGING, zmin=-0.5, zmax=0.5,
                    aspect="auto", title="What each axis measures (loadings)", height=620)
    st.plotly_chart(fig, width="stretch")

takeaway(
    f"**PC1 ({100 * expl[0]:.0f}% of variance)** loads on {describe('PC1')}: it runs from paint-bound bigs on the left "
    f"to ball-handling guards on the right. **PC2 ({100 * expl[1]:.0f}%)** loads on {describe('PC2')}: it separates "
    "spot-up shooters (top) from players the offense runs through (bottom). Roles were found in all 20 dimensions, "
    "so some overlap in this 2D view is expected."
)
