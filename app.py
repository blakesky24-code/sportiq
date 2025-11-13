import streamlit as st
import pandas as pd
import requests
import numpy as np
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="SportIQ", layout="wide")
st.title("⚽ SportIQ — Live Match Predictor")
st.caption("Inspired by SofaScore • Powered by Odds API + AI")

ODDS_API_KEY = st.text_input("Enter your Odds API Key", type="password")

def get_odds_data(sport="soccer", region="uk", market="h2h"):
    url = f"https://api.the-odds-api.com/v4/sports/{sport}/odds/"
    params = {"regions": region, "markets": market, "apiKey": ODDS_API_KEY}
    response = requests.get(url, params=params)
    if response.status_code != 200:
        st.error("Error fetching data. Check your API key and plan.")
        return pd.DataFrame()
    data = response.json()
    if not data:
        st.warning("No live matches available right now.")
        return pd.DataFrame()
    df = pd.json_normalize(data)
    return df

def train_model():
    sample = pd.DataFrame({
        "home_odds": [1.9, 2.1, 1.8, 1.7, 2.4],
        "away_odds": [3.5, 3.2, 3.8, 4.0, 2.9],
        "result": [1, 0, 1, 1, 0]
    })
    X = sample[["home_odds", "away_odds"]]
    y = sample["result"]
    model = LogisticRegression()
    model.fit(X, y)
    return model

model = train_model()

sport = st.sidebar.selectbox("Select Sport", ["soccer"])
region = st.sidebar.text_input("Region", "uk")

if st.sidebar.button("Fetch Matches"):
    if not ODDS_API_KEY:
        st.error("Please enter your Odds API Key above.")
    else:
        with st.spinner("Fetching live data..."):
            df = get_odds_data(sport, region)
            if not df.empty:
                df["home_team"] = df["home_team"].fillna("Unknown")
                df["away_team"] = df["away_team"].fillna("Unknown")
                st.subheader("🔮 AI Predictions")
                for _, row in df.iterrows():
                    try:
                        home_odds = row["bookmakers"][0]["markets"][0]["outcomes"][0]["price"]
                        away_odds = row["bookmakers"][0]["markets"][0]["outcomes"][1]["price"]
                        pred = model.predict(np.array([[home_odds, away_odds]]))[0]
                        result = "🏠 Home Win" if pred == 1 else "🧳 Away/Draw"
                        st.markdown(f"### {row['home_team']} 🆚 {row['away_team']}")
                        st.metric("Prediction", result)
                        st.metric("Home Odds", f"{home_odds}")
                        st.metric("Away Odds", f"{away_odds}")
                        st.divider()
                    except Exception as e:
                        continue
