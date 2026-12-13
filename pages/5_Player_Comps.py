import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.spatial.distance import cdist
from sklearn.neighbors import KDTree

from common import PALETTE, ROLE_COLORS, load_players, setup, takeaway, zmatrix
from features import LABELS, ROLE_FEATURES

setup("5 · Player Comps", "Similarity search (L6): distance measures, k-D tree nearest-neighbor search")
q = load_players()
X = zmatrix(q)

st.markdown("Who plays most like a given player? Every player-season is a point in the 20-dimensional style space; "
            "the most similar players are its nearest neighbors.")
a, b = st.columns([1, 2])
season = a.selectbox("Season", sorted(q["season"].unique(), reverse=True))
names = q.loc[q["season"] == season].sort_values("total_min", ascending=False)["player_name"].tolist()
player = b.selectbox("Player", names)
qi = q.index[(q["season"] == season) & (q["player_name"] == player)][0]

c1, c2, c3 = st.columns(3)
metric = c1.radio("Distance", ["Euclidean", "Cosine", "Mahalanobis"], horizontal=True,
                  help="Euclidean compares the full stat profile; cosine compares only its shape (what a player does "
                       "relatively more of); Mahalanobis discounts stats that move together, like blocks and rim contests.")
pool = c2.radio("Search in", ["All seasons", f"{season} only", "Earlier seasons only"], horizontal=True)
k = c3.slider("Number of comps", 5, 20, 10)

mask = (q["player_name"] != player).to_numpy(copy=True)
if pool.endswith("only") and not pool.startswith("Earlier"):
    mask &= (q["season"] == season).values
elif pool.startswith("Earlier"):
    mask &= (q["season_end"] < q.loc[qi, "season_end"]).values
cand = np.where(mask)[0]
if len(cand) == 0:
    st.warning("No earlier seasons to search.")
    st.stop()

if metric == "Euclidean":
    tree = KDTree(X[cand])
    d, i = tree.query(X[qi:qi + 1], k=min(k, len(cand)))
    idx, dist = cand[i[0]], d[0]
else:
    if metric == "Cosine":
        dd = cdist(X[qi:qi + 1], X[cand], "cosine")[0]
    else:
        dd = cdist(X[qi:qi + 1], X[cand], "mahalanobis", VI=np.linalg.inv(np.cov(X, rowvar=False)))[0]
    o = np.argsort(dd)[:k]
    idx, dist = cand[o], dd[o]

res = q.loc[idx, ["player_name", "season", "team_abbreviation", "role", "pts_36", "ts_pct", "usg_pct"]].assign(distance=dist)
st.markdown(f"**{player} ({season})** — role: <span style='color:{ROLE_COLORS[q.loc[qi, 'role']]}'>●</span> "
            f"{q.loc[qi, 'role']}", unsafe_allow_html=True)
st.dataframe(res.round(3).rename(columns={"pts_36": "pts /36"}), hide_index=True, width="stretch")

best = idx[0]
comp = pd.DataFrame({"stat": [LABELS[f] for f in ROLE_FEATURES] * 2, "z": np.r_[X[qi], X[best]],
                     "who": [f"{player} ({season})"] * 20 + [q.loc[best, "label"]] * 20})
fig = px.bar(comp, x="z", y="stat", color="who", barmode="group", orientation="h",
             color_discrete_sequence=[PALETTE[0], PALETTE[1]], height=720,
             labels={"z": "z-score (0 = league average)", "stat": "", "who": ""},
             title=f"Stat profile vs closest comp ({q.loc[best, 'label']})")
fig.add_vline(x=0, line_color="#999")
st.plotly_chart(fig, width="stretch")
same_role = (res["role"] == q.loc[qi, "role"]).mean()
gap = np.abs(X[qi] - X[best])
diff = [LABELS[ROLE_FEATURES[j]] for j in np.argsort(gap)[::-1][:2]]
takeaway(f"{100 * same_role:.0f}% of the {len(res)} comps share {player}'s role. The biggest differences from the "
         f"closest comp are in {diff[0]} and {diff[1]}. Euclidean search uses a k-D tree, which only visits the parts "
         "of the space that can contain a closer point instead of checking all player-seasons.")
