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

## How to Run This Project

To run this predictor locally, follow these steps in order to set up your environment and generate the data:

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR-USERNAME/nba-game-predictor.git](https://github.com/YOUR-USERNAME/nba-game-predictor.git)
   cd nba-game-predictor
2. **Set up a Virtual Environment and install dependencies:**
    python -m venv venv
    source venv/bin/activate  # On Windows use: venv\Scripts\activate
    pip install pandas scikit-learn nba_api seaborn matplotlib
3. **Step 1: Fetch the Data**
   Run the data fetching script. This will automatically create the `data/` directory (if your script is configured to do so) and pull the raw data from the NBA API.
   ```bash
   python src/fetch_data.py
4. **Step 2: Process the Data**
   python src/process_data.py
5. **Step 3: Train & Predict**
   Now you can train the model or run a matchup prediction!
   ```bash
   python src/predict.py