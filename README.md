# NBA Playoff Game Predictor

A machine learning project that predicts NBA game outcomes using 10 seasons of historical team performance data, rolling statistical trends, and engineered matchup features.

The project builds a complete sports analytics pipeline — from raw NBA API ingestion to feature engineering, model training, exploratory analysis, and matchup prediction.

---

## Project Overview

This project uses historical NBA regular season data from the NBA API to model the probability of a team winning a game based on recent performance metrics.

To better capture team momentum and form, the model leverages 10-game rolling averages for key statistics such as:

- Points per game
- Field goal percentage
- Three-point percentage
- Assists
- Rebounds
- Turnovers

The final dataset transforms games into head-to-head matchup differentials between home and away teams, allowing the model to learn which statistical advantages correlate most strongly with winning outcomes.

---

## Machine Learning Pipeline

```text
NBA API Data
      ↓
Raw Game Dataset
      ↓
Rolling Team Statistics
      ↓
Home vs Away Feature Engineering
      ↓
Differential Metrics
      ↓
Logistic Regression Model
      ↓
Win Probability Prediction
```

---

## Features Engineered

The model uses rolling statistical differentials between the home and away teams:

| Feature | Description |
|---|---|
| `PTS_DIFF` | Difference in rolling points scored |
| `FG_PCT_DIFF` | Field goal percentage differential |
| `FT_PCT_DIFF` | Free throw percentage differential |
| `FG3_PCT_DIFF` | Three-point percentage differential |
| `AST_DIFF` | Assist differential |
| `REB_DIFF` | Rebound differential |
| `TOV_DIFF` | Turnover differential |

These features are calculated using a 10-game rolling average to better represent recent team performance rather than season-long averages.

---

## Model Details

### Algorithm
- Logistic Regression (`scikit-learn`)

### Training Setup
- 80/20 train-test split
- Historical data spanning 2015–2025 NBA seasons
- Binary classification target:
  - `1` = Home team wins
  - `0` = Home team loses

### Baseline Accuracy
- ~57–62%

This performance is competitive for sports outcome prediction, where game variance and uncertainty are inherently high.

---

## Exploratory Data Analysis

The project includes notebook-based analysis and visualization of:

- Logistic Regression feature importance
- Statistical drivers of winning
- Correlation heatmaps
- Team performance relationships

Example visualizations:
- Feature importance bar charts
- Correlation matrices between engineered metrics

---

## Project Structure

```text
nba-game-predictor/
│
├── data/
│   ├── nba_raw_data.csv
│   └── nba_features.csv
│
├── notebooks/
│   └── analysis.ipynb
│
├── src/
│   ├── fetch_data.py
│   ├── process_data.py
│   ├── train_model.py
│   └── predict.py
│
└── README.md
```

---

## Tech Stack

### Languages & Libraries
- Python
- Pandas
- Scikit-Learn
- NBA_API
- Seaborn
- Matplotlib

### Concepts Used
- Feature Engineering
- Rolling Window Statistics
- Binary Classification
- Logistic Regression
- Data Visualization
- Sports Analytics

---

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/nba-game-predictor.git
cd nba-game-predictor
```

---

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

#### macOS/Linux
```bash
source venv/bin/activate
```

#### Windows
```bash
venv\Scripts\activate
```

---

### 3. Install Dependencies

```bash
pip install pandas scikit-learn nba_api seaborn matplotlib
```

---

### 4. Fetch Historical NBA Data

```bash
python src/fetch_data.py
```

This script:
- Pulls 10 NBA seasons of historical game data
- Connects directly to the NBA API
- Saves the dataset to `data/nba_raw_data.csv`

---

### 5. Process and Engineer Features

```bash
python src/process_data.py
```

This step:
- Creates rolling averages
- Separates home and away teams
- Engineers matchup differential features
- Produces `data/nba_features.csv`

---

### 6. Train the Model

```bash
python src/train_model.py
```

Outputs:
- Model accuracy
- Feature importance visualization

---

### 7. Run a Matchup Prediction

```bash
python src/predict.py
```

Example output:

```text
--- NBA Matchup Predictor ---
CLE @ DET
Home Team Win Probability: 61.42%
Predicted Winner: DET
------------------------------
```

---

## Example Insights

Some notable findings from the analysis:

- Point differential was one of the strongest predictors of winning.
- Recent shooting efficiency had a measurable impact on game outcomes.
- Turnover differential negatively correlated with win probability.
- Rolling statistics outperformed raw season averages in predictive usefulness.

---

## Future Improvements

Potential enhancements include:

- Advanced models (XGBoost, Random Forests)
- Elo rating integration
- Player-level injury tracking
- Live game prediction API
- Hyperparameter tuning
- Cross-validation
- Playoff-specific modeling
- Deployment as a web application

---

## Why This Project Matters

Sports prediction is a challenging machine learning problem due to:
- high variance
- small sample sizes
- constantly changing team dynamics

This project demonstrates:
- end-to-end ML workflow design
- real-world data engineering
- statistical feature creation
- predictive modeling
- visualization and analysis skills

---

## Author

Raymond Arowolo  
GitHub: https://github.com/gulliver124