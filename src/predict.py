import pandas as pd
from sklearn.linear_model import LogisticRegression

# 1. Load and Train on the full dataset for the best results
df = pd.read_csv("data/nba_features.csv").dropna()
features = ['HOME_TEAM', 'PTS_ROLLING', 'FG_PCT_ROLLING', 'FT_PCT_ROLLING', 
            'FG3_PCT_ROLLING', 'AST_ROLLING', 'REB_ROLLING', 'TOV_ROLLING']

X = df[features]
y = df['WON']
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

def get_team_stats(team_abbr):
    """Gets the most recent rolling stats for a specific team."""
    team_recent = df[df['TEAM_ABBREVIATION'] == team_abbr].iloc[-1]
    return team_recent

def predict_matchup(home_team_abbr, away_team_abbr):
    try:
        home_stats = get_team_stats(home_team_abbr)
        away_stats = get_team_stats(away_team_abbr)
        
        # 1. Build the list of values
        values = [1] # Home Court Advantage
        for stat in ['PTS_ROLLING', 'FG_PCT_ROLLING', 'FT_PCT_ROLLING', 'FG3_PCT_ROLLING', 'AST_ROLLING', 'REB_ROLLING', 'TOV_ROLLING']:
            values.append(home_stats[stat])
        
        # FIX: Convert the list into a DataFrame with the correct feature names
        input_df = pd.DataFrame([values], columns=features)
        
        # 2. Predict using the DataFrame instead of a raw list
        prob = model.predict_proba(input_df)[0][1]
        
        print(f"\n--- NBA Matchup Predictor ---")
        print(f"{away_team_abbr} @ {home_team_abbr}")
        print(f"Home Team Win Probability: {prob:.2%}")
        
        if prob > 0.5:
            print(f"Predicted Winner: {home_team_abbr}")
        else:
            print(f"Predicted Winner: {away_team_abbr}")
        print("-" * 30)
        
    except Exception as e:
        print(f"Error: Make sure abbreviations are correct (e.g., 'GSW', 'LAL')! \n{e}")

# --- TEST IT HERE ---
predict_matchup('DET', 'CLE')