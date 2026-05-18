import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

def train():
    df = pd.read_csv("../data/nba_features.csv")
    
    # Define features
    features = ['HOME_TEAM', 'PTS_ROLLING', 'FG_PCT_ROLLING', 'FT_PCT_ROLLING', 
                'FG3_PCT_ROLLING', 'AST_ROLLING', 'REB_ROLLING', 'TOV_ROLLING']
    
    # NEW: Drop any rows that have NaN in our specific feature columns
    # This cleans up any leftover missing data from the API
    df = df.dropna(subset=features + ['WON'])
    
    X = df[features]
    y = df['WON']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize and Train Model
    # We increase max_iter to 1000 to ensure the model converges
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    importance = model.coef_[0]
    feature_names = features
    feature_importance = pd.DataFrame({'Feature': feature_names, 'Importance': importance})
    feature_importance = feature_importance.sort_values(by='Importance', ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', hue='Feature', data=feature_importance, palette='magma', legend=False)
    plt.title('NBA Win Predictors: What actually matters?')
    plt.show()

    # Evaluate
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    print("-" * 30)
    print(f"Model Accuracy: {accuracy:.2%}")
    print("-" * 30)
    
    # Feature Importance Visualization
    importance = pd.DataFrame({'Feature': features, 'Importance': model.coef_[0]})
    importance = importance.sort_values('Importance', ascending=False)
    
    sns.barplot(x='Importance', y='Feature', data=importance)
    plt.title("Predictors of Winning (Logistic Regression Coefficients)")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    train()