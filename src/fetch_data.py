import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder
import time

# List of seasons to pull
seasons = [f"{year}-{str(year+1)[2:]}" for year in range(2015, 2025)]

def fetch_and_save():
    all_games = []
    for season in seasons:
        print(f"Fetching {season}...")
        game_finder = leaguegamefinder.LeagueGameFinder(
            season_nullable=season, 
            league_id_nullable='00', 
            season_type_nullable='Regular Season'
        )
        all_games.append(game_finder.get_data_frames()[0])
        time.sleep(1) # Sleep to avoid API blocks

    df_raw = pd.concat(all_games, ignore_index=True)
    df_raw.to_csv("nba_raw_data.csv", index=False)
    print("Done! raw_data.csv created.")

if __name__ == "__main__":
    fetch_and_save()