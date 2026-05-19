import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "data"))

def train():
    features_path = os.path.join(DATA_DIR, "nba_features.csv")
    df = pd.read_csv(features_path)
    
    # FIX 1: Use the differential features you engineered in process_data.py!
    features = ['PTS_DIFF', 'FG_PCT_DIFF', 'FT_PCT_DIFF', 
                'FG3_PCT_DIFF', 'AST_DIFF', 'REB_DIFF', 'TOV_DIFF']
    
    # FIX 2: Your target variable is now 'WON_HOME' (Did the home team win?)
    target = 'WON_HOME'
    
    # Drop any rows that have NaN in our specific feature columns
    df = df.dropna(subset=features + [target])
    
    X = df[features]
    y = df[target]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize and Train Model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    # Evaluate
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    print("-" * 30)
    print(f"Model Accuracy: {accuracy:.2%}")
    print("-" * 30)
    
    # Feature Importance Visualization
    importance = pd.DataFrame({'Feature': features, 'Importance': model.coef_[0]})
    importance = importance.sort_values('Importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', hue='Feature', data=importance, palette='magma', legend=False)
    plt.title("Predictors of Winning (Logistic Regression Coefficients)")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    train()