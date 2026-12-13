"""Discover player roles: standardize features, run PCA and k-means, name the clusters, save results.

Run from the repository root after build_dataset.py:  python scripts/fit_roles.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features import ROLE_FEATURES, standardize  # noqa: E402

K = 8
SEED = 0


def name_roles(centers):
    left = list(centers.index)
    names = {}

    def take(name, col, pick=max):
        c = pick(left, key=lambda i: centers.loc[i, col])
        names[c] = name
        left.remove(c)

    take("Hub Bigs", "post_touches_36")
    take("Rim Runners", "three_rate", min)
    take("Primary Creators", "ball_time_share")
    take("Connector Guards", "ast_pct")
    take("Spot-Up Shooters", "three_rate")
    take("Stretch Bigs", "rim_contests_36")
    take("Shot-Making Wings", "usg_pct")
    names[left[0]] = "Defensive Role Wings"
    return names


def main():
    df = pd.read_csv(ROOT / "data" / "player_seasons.csv")
    q = df[df["qualified"]].reset_index(drop=True)
    Z = standardize(q)
    X = Z.values

    rows = []
    for k in range(3, 11):
        labels = [KMeans(k, n_init=20, random_state=s).fit_predict(X) for s in range(4)]
        km = KMeans(k, n_init=20, random_state=SEED).fit(X)
        rows.append(dict(k=k, sse=km.inertia_, silhouette=silhouette_score(X, km.labels_),
                         stability=np.mean([adjusted_rand_score(labels[0], l) for l in labels[1:]])))
    pd.DataFrame(rows).round(4).to_csv(ROOT / "data" / "model_selection.csv", index=False)

    km = KMeans(K, n_init=50, random_state=SEED).fit(X)
    centers = pd.DataFrame(km.cluster_centers_, columns=ROLE_FEATURES)
    names = name_roles(centers)
    centers.index = [names[i] for i in centers.index]
    centers.round(4).to_csv(ROOT / "data" / "role_centers.csv", index_label="role")

    dist = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
    out = q[["player_id", "season"]].assign(role=[names[c] for c in km.labels_], dist_to_center=dist.round(4))
    out.to_csv(ROOT / "data" / "roles.csv", index=False)
    print(out["role"].value_counts().to_string())


if __name__ == "__main__":
    main()
