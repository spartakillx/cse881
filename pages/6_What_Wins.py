import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import PALETTE, ROLE_COLORS, ROLES, setup, takeaway, team_table

setup("6 · What Wins", "Regression (L7): ridge regression, cross-validation")
t = team_table()
seasons = sorted(t["season"].unique(), reverse=True)
sel = st.sidebar.multiselect("Seasons", seasons, seasons)
t = t[t["season"].isin(sel)]
if t["season"].nunique() < 3:
    st.warning("Pick at least 3 seasons.")
    st.stop()

st.markdown(
    f"**Question:** do teams that give more minutes to certain roles play better? Unit of analysis: {len(t)} team-seasons. "
    "**Target:** team net rating (points scored minus allowed per 100 possessions), computed as the minutes-weighted "
    "average of its players' on-court net ratings. **Predictors:** the share of team minutes played by each role."
)

tab1, tab2, tab3 = st.tabs(["Which roles go with winning?", "How much does role mix explain?", "Check the target"])

with tab1:
    rows = []
    for r in ROLES:
        x, y = t[r], t["net"]
        rr = np.corrcoef(x, y)[0, 1]
        z, se = np.arctanh(rr), 1 / np.sqrt(len(t) - 3)
        rows.append(dict(role=r, r=rr, lo=np.tanh(z - 1.96 * se), hi=np.tanh(z + 1.96 * se)))
    c = pd.DataFrame(rows).sort_values("r")
    fig = go.Figure(go.Bar(x=c["r"], y=c["role"], orientation="h", marker_color=[ROLE_COLORS[r] for r in c["role"]],
                           error_x=dict(type="data", symmetric=False, array=c["hi"] - c["r"], arrayminus=c["r"] - c["lo"],
                                        color="#666")))
    fig.add_vline(x=0, line_color="#999")
    fig.update_layout(title="Correlation between a role's share of team minutes and team net rating (95% CI)",
                      xaxis_title="Correlation r", height=440)
    st.plotly_chart(fig, width="stretch")
    pos = c[c["lo"] > 0]["role"].tolist()
    neg = c[c["hi"] < 0]["role"].tolist()
    takeaway(
        (f"Clearly positive (interval above 0): **{', '.join(pos)}**. " if pos else "No role is clearly positive. ")
        + (f"Clearly negative: **{', '.join(neg)}**. " if neg else "No role is clearly negative. ")
        + f"Even the strongest link is weak (|r| ≤ {c['r'].abs().max():.2f}). Correlation is not causation: bad teams "
          "may hand minutes to young volume scorers because they are rebuilding, not lose because of them."
    )
    role = st.selectbox("Look at one role", ROLES, index=ROLES.index(c.iloc[-1]["role"]))
    fig = px.scatter(t, x=role, y="net", hover_name=t["team"] + " " + t["season"], opacity=0.7, trendline="ols",
                     trendline_color_override="#191919",
                     labels={role: f"{role}: share of team minutes (%)", "net": "Team net rating"})
    fig.update_traces(marker=dict(size=8, color=ROLE_COLORS[role], line=dict(color="white", width=1)), selector=dict(mode="markers"))
    st.plotly_chart(fig, width="stretch")

with tab2:
    st.markdown(
        "Three ridge regression models are compared with **leave-one-season-out cross-validation**: train on all "
        "seasons but one, predict the held-out season, repeat. This tests whether a pattern holds in seasons the model "
        "has never seen.\n\n"
        "- **A · Role mix:** the 8 role shares.\n"
        "- **B · Player quality:** the team's minutes-weighted true shooting % and average age.\n"
        "- **C · Both.**"
    )
    alpha = st.select_slider("Ridge penalty α", [0.1, 1, 3, 10, 30, 100], 10)
    y = t["net"].values
    groups = t["season"].values
    sets = {"A · Role mix": ROLES, "B · Player quality": ["ts", "age"], "C · Both": ROLES + ["ts", "age"]}
    res, preds = [], {}
    for name, cols in sets.items():
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        p = cross_val_predict(model, t[cols].values, y, groups=groups, cv=LeaveOneGroupOut())
        preds[name] = p
        res.append(dict(Model=name, **{"CV R²": 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2),
                                       "CV RMSE (net rating)": np.sqrt(np.mean((y - p) ** 2))}))
    res = pd.DataFrame(res).round(3)
    st.dataframe(res, hide_index=True)
    fig = px.bar(res, x="CV R²", y="Model", orientation="h", title="Share of team-quality differences explained (held-out seasons)")
    fig.update_traces(marker_color=PALETTE[0])
    fig.update_xaxes(range=[min(0, res["CV R²"].min()), 1])
    st.plotly_chart(fig, width="stretch")

    full = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(t[sets["C · Both"]].values, y)
    sc, rg = full.named_steps["standardscaler"], full.named_steps["ridge"]
    per_unit = rg.coef_ / sc.scale_
    eff = pd.DataFrame({"Predictor": ROLES + ["True shooting % (+1 pt)", "Average age (+1 year)"],
                        "Effect on net rating": np.r_[per_unit[:8] * 10, per_unit[8] * 0.01, per_unit[9]]})
    fig = px.bar(eff.sort_values("Effect on net rating"), x="Effect on net rating", y="Predictor", orientation="h",
                 title="Model C: change in net rating for +10 pts of minutes share (roles) or the stated unit", height=460)
    fig.update_traces(marker_color=[PALETTE[0] if v >= 0 else PALETTE[7] for v in eff.sort_values("Effect on net rating")["Effect on net rating"]])
    st.plotly_chart(fig, width="stretch")
    a_r2, b_r2, c_r2 = res["CV R²"].tolist()
    takeaway(f"Role mix alone explains **{100 * a_r2:.0f}%** of the differences in team net rating in unseen seasons; "
             f"player quality (shooting efficiency and experience) explains **{100 * b_r2:.0f}%**; both together "
             f"**{100 * c_r2:.0f}%**. *What kind* of players a team has matters much less than *how good* they are.")

with tab3:
    r = np.corrcoef(t["net"], t["win_pct"])[0, 1]
    fig = px.scatter(t, x="net", y="win_pct", hover_name=t["team"] + " " + t["season"], opacity=0.7,
                     labels={"net": "Team net rating (from player minutes)", "win_pct": "Win % (approx.)"},
                     title=f"Does the constructed net rating track winning? r = {r:.2f}")
    fig.update_traces(marker=dict(size=8, color=PALETTE[0], line=dict(color="white", width=1)))
    st.plotly_chart(fig, width="stretch")
    st.caption("Win % comes from the record in games played by the team's most-used player, so it is approximate. "
               f"A correlation of {r:.2f} confirms the constructed net rating is a sound measure of team quality.")
