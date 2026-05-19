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

The model utilizes a 10-game rolling average to account for team momentum and efficiency differentials, achieving a baseline accuracy of ~57–62%.

## How to Run This Project

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/nba-game-predictor.git
cd nba-game-predictor
```

### 2. Set up a virtual environment and install dependencies

```bash
python -m venv venv

# macOS/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

Install the required packages:

```bash
pip install pandas scikit-learn nba_api seaborn matplotlib
```

### 3. Fetch the data

Run the data fetching script. This will automatically create the `data/` directory and pull the raw data from the NBA API.

```bash
python src/fetch_data.py
```

### 4. Process the data

```bash
python src/process_data.py
```

### 5. Train the model and generate predictions

```bash
python src/predict.py
```