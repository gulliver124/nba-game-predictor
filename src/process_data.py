import pandas as pd
import os

# Setup absolute paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "data"))

# Load raw data safely
raw_data_path = os.path.join(DATA_DIR, "nba_raw_data.csv")

def process_pro():
    df = pd.read_csv(raw_data_path)
    df['WON'] = df['WL'].apply(lambda x: 1 if x == 'W' else 0)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    
    # 1. Get Rolling Stats per team
    stat_cols = ['PTS', 'FG_PCT', 'FT_PCT', 'FG3_PCT', 'AST', 'REB', 'TOV']
    df = df.sort_values(['TEAM_ID', 'GAME_DATE'])
    df_rolling = df.groupby('TEAM_ID')[stat_cols].transform(lambda x: x.shift(1).rolling(10).mean())
    df_rolling.columns = [f"{col}_ROLLING" for col in df_rolling.columns]
    df = pd.concat([df, df_rolling], axis=1).dropna(subset=['PTS_ROLLING'])

    # 2. Separate Home and Away rows
    home_df = df[df['MATCHUP'].str.contains('vs.')].copy()
    away_df = df[df['MATCHUP'].str.contains('@')].copy()

    # 3. Merge them on Game_ID so we have both teams in one row
    # We rename columns to _HOME and _AWAY
    merged = pd.merge(home_df, away_df, on='GAME_ID', suffixes=('_HOME', '_AWAY'))

    # 4. Calculate DIFFERENCES (Home - Away)
    for col in stat_cols:
        merged[f'{col}_DIFF'] = merged[f'{col}_ROLLING_HOME'] - merged[f'{col}_ROLLING_AWAY']

    features_path = os.path.join(DATA_DIR, "nba_features.csv")
    merged.to_csv(features_path, index=False)
    print("Pro Features Created!")
if __name__ == "__main__":
    process_pro()