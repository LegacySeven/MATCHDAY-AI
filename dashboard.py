import json
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

from src.data_ingestion import load_all_data, load_recent_matches
from src.inference import init_saved_predictor

st.set_page_config(page_title="Football Predictor AI", layout="wide")

@st.cache_resource
def load_system():
    history = load_recent_matches(load_all_data())
    return history, init_saved_predictor(history)

st.title("⚽ Agentic Football Predictor")
with st.spinner("Loading match history and forecast model..."):
    try:
        enriched_df, predictor = load_system()
    except Exception as e:
        st.error(f"System not ready. Run main.py first. Error: {e}")
        st.stop()

# ═══════════════════════════════════════════════════════════════════════
# Tabs
# ═══════════════════════════════════════════════════════════════════════
tab_predict, tab_value = st.tabs(["🎯 Match Predictor", "📡 Live Value Bets"])

# ── Tab 1: Match Predictor ────────────────────────────────────────────
with tab_predict:
    # Get available leagues and teams
    leagues = sorted(enriched_df["League"].unique().tolist())

    st.sidebar.header("Match Selection")
    selected_league = st.sidebar.selectbox("League", leagues)

    # Filter teams by league
    league_df = enriched_df[enriched_df["League"] == selected_league]
    teams = sorted(set(league_df["HomeTeam"]).union(set(league_df["AwayTeam"])))

    home_team = st.sidebar.selectbox("Home Team", teams)
    away_team = st.sidebar.selectbox("Away Team", teams, index=min(1, len(teams)-1))
    fixture_date = st.sidebar.date_input("Fixture date")

    if st.sidebar.button("Predict Match"):
        if home_team == away_team:
            st.error("Home and Away teams must be different!")
        else:
            with st.spinner("Calculating probabilities..."):
                forecast = predictor.forecast(home_team, away_team, selected_league, fixture_date.isoformat())
                preds = forecast["predictions"]
                
                home_goals = preds.get("Home Goals", 0)
                away_goals = preds.get("Away Goals", 0)
                
                # Layout
                col1, col2, col3 = st.columns(3)
                
                col1.metric("Expected Home Goals", f"{home_goals:.2f}")
                col2.metric("vs", "-")
                col3.metric("Expected Away Goals", f"{away_goals:.2f}")
                st.subheader("Projected starting XIs")
                lineup_columns = st.columns(2)
                for column, side, team in zip(lineup_columns, ("Home", "Away"), (home_team, away_team)):
                    players = forecast["predicted_xi"][side]
                    with column:
                        st.markdown(f"**{team}**")
                        if players:
                            st.write(f"{len(players)} of 11 projected")
                            st.write(", ".join(player["name"] for player in players))
                        else:
                            st.write("Recent player selections unavailable")
                
                st.divider()
                
                probabilities = forecast["outcome_probabilities"]
                markets = forecast["markets"]
                st.subheader("Match outcome")
                st.write(f"Model pick · **{forecast['outcome_pick'].title()}**")
                if forecast["draw_aware_pick"] != forecast["outcome_pick"]:
                    st.caption(f"Draw-aware pick · {forecast['draw_aware_pick'].title()}")
                if forecast["out_of_sample"] is False:
                    st.info(f"The model was trained through {forecast['model_trained_through']}.")
                
                m1, m2, m3 = st.columns(3)
                with m1:
                    st.metric("Home win", f"{probabilities['home']:.1%}")
                with m2:
                    st.metric("Draw", f"{probabilities['draw']:.1%}")
                with m3:
                    st.metric("Away win", f"{probabilities['away']:.1%}")
                    
                st.divider()
                
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("### Goals Market")
                    st.write(f"**Over 2.5 Goals** {markets['over_2_5']:.1%}")
                    st.write(f"**Under 2.5 Goals** {markets['under_2_5']:.1%}")
                with c2:
                    st.markdown("### BTTS Market")
                    st.write(f"**Both Teams to Score (Yes)** {markets['btts_yes']:.1%}")
                    st.write(f"**Both Teams to Score (No)** {markets['btts_no']:.1%}")
                    
                # Radar Chart
                st.subheader("Team Matchup Profile")
                
                categories = ['Goals', 'Shots on Target', 'Corners']
                
                fig = go.Figure()
                
                fig.add_trace(go.Scatterpolar(
                      r=[preds['Home Goals'], preds['Home Shots on Target'], preds['Home Corners']],
                      theta=categories,
                      fill='toself',
                      name=home_team
                ))
                fig.add_trace(go.Scatterpolar(
                      r=[preds['Away Goals'], preds['Away Shots on Target'], preds['Away Corners']],
                      theta=categories,
                      fill='toself',
                      name=away_team
                ))
                
                fig.update_layout(
                  polar=dict(
                    radialaxis=dict(
                      visible=True,
                      range=[0, max(preds['Home Corners'], preds['Away Corners'], 8)]
                    )),
                  showlegend=True
                )
                
                st.plotly_chart(fig, width="stretch")

# ── Tab 2: Live Value Bets ────────────────────────────────────────────
with tab_value:
    st.subheader("📡 Live Value Bets")
    try:
        with open("data/processed/value_bets_today.json") as fh:
            report = json.load(fh)
    except FileNotFoundError:
        st.warning("No live predictions yet — run `python live_predictions.py` first.")
        report = None

    if report is not None:
        if not report:
            st.info("No value bets found for today's fixtures.")
        else:
            df_vb = pd.DataFrame(report)
            df_vb["edge_pct"] = (df_vb["best_edge"] * 100).round(1)
            st.dataframe(
                df_vb[["league", "fixture", "kickoff", "best_bet", "edge_pct"]],
                use_container_width=True,
            )
