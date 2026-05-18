# NBA Playoff Game Predictor
An ML-based approach to predicting NBA game outcomes using 10 years of historical data.

## Project Structure
- `data/`: Raw and engineered datasets.
- `src/`: Python scripts for data ETL and model training.
- `notebooks/`: Exploratory Data Analysis and visualizations.

## Tech Stack
- **Python** (Pandas, Scikit-Learn)
- **NBA_API** (Data Sourcing)
- **Seaborn/Matplotlib** (Data Visualization)

## Key Insight
The model utilizes a 10-game rolling average to account for team momentum and efficiency differentials, achieving a baseline accuracy of ~57-62%.