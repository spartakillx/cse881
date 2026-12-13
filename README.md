# 🏀 Beyond Positions: What Roles Really Exist in Today's NBA?

Guard, forward and center no longer describe how NBA players play. This project uses **NBA.com player-tracking data**
from the **2025-26 season back to 2015-16** to discover data-driven player roles, track how the role mix has changed,
and test whether a team's role mix predicts winning. It is delivered as an interactive Streamlit app.

## Key findings

- **Eight roles** emerge from 20 style features: Primary Creators, Shot-Making Wings, Connector Guards, Spot-Up
  Shooters, Defensive Role Wings, Stretch Bigs, Hub Bigs and Rim Runners.
- **The big man is shrinking.** The three big-man roles played 34% of all minutes in 2015-16 and 24% in 2025-26;
  Rim Runners fell the most (13.9% → 9.2%) and Spot-Up Shooters grew the most (12.2% → 16.3%).
- **Role mix is not destiny.** Across 330 team-seasons, role mix explains about 5% of the differences in team net
  rating in held-out seasons, versus about 41% for player quality (shooting efficiency and experience).
- **Some players fit no role**: Jokić, Zion Williamson, Josh Giddey and Draymond Green in 2025-26; Ben Simmons and
  Victor Wembanyama across the decade.

## Pages and methods

| Page | Question | Course topic |
|---|---|---|
| 1 · Data & Features | How do 14 raw tables become 20 clean style features? | Data quality, preprocessing |
| 2 · Style Map | What are the main axes of playing style? | PCA (computed from scratch) |
| 3 · Roles | What roles exist, and how many? | k-means clustering, model selection (SSE, silhouette, stability) |
| 4 · Role Evolution | How has the role mix changed since 2015-16? | Cluster results over time, aggregation |
| 5 · Player Comps | Who plays most like a given player? | Similarity search (Euclidean with k-D tree, cosine, Mahalanobis) |
| 6 · What Wins | Does role mix predict team quality? | Ridge regression, leave-one-season-out cross-validation |
| 7 · One of a Kind | Which players does no role describe? | Anomaly detection (role distance, k-NN distance, LOF) |

## Data-quality decisions

- **Minutes filter:** player-seasons with fewer than 500 total minutes are excluded from the analysis (they still
  keep about 94% of all minutes played); per-36 rates from tiny samples are mostly noise.
- **Tracking change in 2024-25:** drives, touches, paint / post touches, ball-holding time and rim contests jump or
  drop sharply from 2023-24 to 2024-25, a change in measurement rather than style. These six features are
  standardized within each season; the other 14 are standardized across all seasons so real trends are kept.
- **Speed errors in 2025-26:** 35 player-seasons report whole-game average speeds of 6–15 mph (normal is about
  4–5), so speed and distance are not used.
- **Extreme values:** z-scores are capped at ±4 so a rate with a tiny denominator cannot dominate distances.
- **Traded players** appear as one row under their last team and are left out of team-level analysis.

## Run locally

```bash
pip install -r requirements.txt
streamlit run Home.py
```

## Rebuild the data and roles

```bash
python scripts/build_dataset.py   # data/raw/ -> data/player_seasons.csv
python scripts/fit_roles.py       # -> data/roles.csv, data/role_centers.csv, data/model_selection.csv
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. On <https://share.streamlit.io>, click **Create app**, choose the repository and branch.
3. Set **Main file path** to `Home.py` and deploy. All data is bundled; no API keys are needed.

## Data source

Regular-season player statistics from NBA.com (LeagueDashPlayerStats base and advanced, and 12 LeagueDashPtStats
tracking tables), 2015-16 to 2025-26, retrieved with the `nba_api` client and published in the GitHub repository
[gamerOZZY/StatToStars_ML](https://github.com/gamerOZZY/StatToStars_ML). Raw files are in `data/raw/`.

## Project structure

```
Home.py                  landing page: question, findings, roadmap
pages/                   seven analysis pages
features.py              feature list and standardization rules
common.py                data loading, role names and colours, team table
scripts/build_dataset.py merges raw tables into one player-season table
scripts/fit_roles.py     k-means role discovery and model selection
data/                    processed data and saved role assignments
data/raw/                original NBA.com tables, one folder per season
```
