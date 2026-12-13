import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from common import PALETTE, load_players, season_picker, setup, takeaway, zmatrix
from features import LABELS, ROLE_FEATURES

setup("7 · One of a Kind", "Anomaly detection (L20): clustering-based, proximity-based and density-based scores")
q = load_players()
X = zmatrix(q)


@st.cache_data
def scores(k):
    Xa = zmatrix(load_players())
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xa)
    knn = nn.kneighbors(Xa)[0][:, -1]
    lof = -LocalOutlierFactor(n_neighbors=k).fit(Xa).negative_outlier_factor_
    return knn, lof


st.markdown(
    "Which players does no role describe? Three anomaly scores, each comparing a player-season with **all 11 seasons** "
    "of players:\n"
    "- **Role distance** (clustering-based): how far the player is from the centre of his own role.\n"
    "- **k-NN distance** (proximity-based): distance to his k-th most similar player-season.\n"
    "- **LOF** (density-based): how isolated he is compared with how isolated his neighbors are."
)
k = st.sidebar.slider("k (neighbors) for k-NN and LOF", 5, 50, 15)
knn, lof = scores(k)
q = q.assign(role_dist=q["dist_to_center"], knn_dist=knn, lof=lof)
for c in ["role_dist", "knn_dist", "lof"]:
    q[f"{c}_rank"] = q[c].rank(pct=True)
q["uniqueness"] = 100 * q[["role_dist_rank", "knn_dist_rank", "lof_rank"]].mean(axis=1)

season = season_picker(q, "uniq")
min_m = st.sidebar.slider("Only players with at least this many minutes", 500, 2500, 1500, 100,
                          help="Low-minute players can look unique because of small samples, so the default "
                               "focuses on regular rotation players.")
n = st.slider("How many to flag", 5, 30, 12)
d = q[(q["season"] == season) & (q["total_min"] >= min_m)].sort_values("uniqueness", ascending=False)
top = d.head(n).copy()
Z = pd.DataFrame(X[top.index], columns=ROLE_FEATURES, index=top.index)
top["What stands out"] = [", ".join(f"{LABELS[f]} {Z.loc[i, f]:+.1f} SD" for f in Z.loc[i].abs().sort_values(ascending=False).index[:3])
                          for i in top.index]
st.dataframe(top[["player_name", "team_abbreviation", "role", "uniqueness", "What stands out", "role_dist", "knn_dist", "lof", "total_min"]]
             .rename(columns={"uniqueness": "uniqueness (0–100)", "role_dist": "role distance", "knn_dist": "k-NN distance", "total_min": "minutes"})
             .round(2), hide_index=True, width="stretch")

Xc = X - X.mean(axis=0)
_, _, Vt = np.linalg.svd(Xc, full_matrices=False)
P = Xc @ Vt[:2].T
d = d.assign(PC1=P[d.index, 0], PC2=P[d.index, 1], flag=np.where(d.index.isin(top.index), "Flagged", "Other players"))
fig = px.scatter(d.sort_values("flag", ascending=False), x="PC1", y="PC2", color="flag", hover_name="player_name",
                 color_discrete_map={"Other players": "#c8c8c8", "Flagged": PALETTE[7]}, opacity=0.8,
                 labels={"PC1": "PC1: interior big ↔ ball-handler", "PC2": "PC2: ball involvement ↔ off-ball shooter", "flag": ""},
                 title=f"Flagged players on the style map, {season}")
fig.update_traces(marker=dict(size=9, line=dict(color="white", width=1)))
for _, r in d[d["flag"] == "Flagged"].head(8).iterrows():
    fig.add_annotation(x=r["PC1"], y=r["PC2"], text=r["player_name"], showarrow=False, yshift=12, font=dict(size=11))
fig.update_layout(height=600)
st.plotly_chart(fig, width="stretch")

st.write(f"Most unique player-seasons across all 11 seasons ({min_m}+ minutes)")
at = q[q["total_min"] >= min_m].nlargest(10, "uniqueness")
st.dataframe(at[["player_name", "season", "team_abbreviation", "role", "uniqueness"]].round(1), hide_index=True, width="stretch")

c = q[["role_dist", "knn_dist", "lof"]].corr(method="spearman").round(2)
st.write("Do the three scores agree? (Spearman rank correlation, all seasons)")
st.dataframe(c.rename(index={"role_dist": "Role distance", "knn_dist": "k-NN distance", "lof": "LOF"},
                      columns={"role_dist": "Role distance", "knn_dist": "k-NN distance", "lof": "LOF"}))
lead = top.iloc[0]
takeaway(f"Most unique player-season in {season}: **{lead['player_name']}** ({lead['role']}), standing out on "
         f"{lead['What stands out']}. Distance-based scores flag players who are extreme on many stats at once; "
         "LOF flags players in sparse parts of the style space even when they are not extreme, so averaging the three "
         "ranks gives a more robust uniqueness score than any one method.")
