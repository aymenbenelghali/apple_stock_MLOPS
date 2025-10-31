import pandas as pd
import numpy as np
import os
import joblib
import mlflow
import mlflow.sklearn
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

def train_model(data_path, model_path):
    try:
        print(f"Loading data from {data_path}...")
        data = pd.read_csv(data_path, skiprows=2)
        print("Data preview:")
        print(data.head())

        # Rename columns
        data.rename(columns={
            'Unnamed: 1': 'Close',
            'Unnamed: 2': 'High',
            'Unnamed: 3': 'Low',
            'Unnamed: 4': 'Open',
            'Unnamed: 5': 'Volume'
        }, inplace=True)

        if 'Date' in data.columns:
            data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
            data.set_index('Date', inplace=True)
        else:
            raise ValueError("Expected 'Date' column not found.")

        for col in ['Close', 'High', 'Low', 'Open', 'Volume']:
            data[col] = pd.to_numeric(data[col], errors='coerce')

        data.dropna(inplace=True)

        # Feature engineering
        data['Previous Close'] = data['Close'].shift(1)
        data['Daily Return'] = data['Close'].pct_change(fill_method=None)
        data['Volume Change'] = data['Volume'].pct_change(fill_method=None)
        data['7-Day MA'] = data['Close'].rolling(window=7).mean()
        data['30-Day MA'] = data['Close'].rolling(window=30).mean()

        def calculate_rsi(df, window=14):
            delta = df['Close'].diff()
            gain = delta.where(delta > 0, 0).rolling(window=window).mean()
            loss = -delta.where(delta < 0, 0).rolling(window=window).mean()
            rs = gain / loss
            return 100 - (100 / (1 + rs))

        data['RSI'] = calculate_rsi(data)
        data['20-Day MA'] = data['Close'].rolling(window=20).mean()
        data['20-Day Std'] = data['Close'].rolling(window=20).std()
        data['Upper Band'] = data['20-Day MA'] + (2 * data['20-Day Std'])
        data['Lower Band'] = data['20-Day MA'] - (2 * data['20-Day Std'])

        data.dropna(inplace=True)

        # Features and target
        X = data[['Previous Close', 'Daily Return', 'Volume Change', '7-Day MA', '30-Day MA', 'RSI', 'Upper Band', 'Lower Band']]
        y = data['Close']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

        # MLflow experiment
        with mlflow.start_run():
            print("Tuning hyperparameters...")
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [3, 5, 10],
                'learning_rate': [0.01, 0.1],
                'subsample': [0.8, 1.0]
            }

            grid_search = GridSearchCV(XGBRegressor(random_state=42, verbosity=0),
                                       param_grid,
                                       scoring='neg_mean_absolute_error',
                                       cv=3,
                                       n_jobs=-1)
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            print(f"Best parameters: {grid_search.best_params_}")

            # Log best parameters
            for param, value in grid_search.best_params_.items():
                mlflow.log_param(param, value)

            # Evaluation
            y_pred = best_model.predict(X_test)
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)

            # Log metrics
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("mse", mse)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("r2", r2)

            # Save model
            mlflow.sklearn.log_model(best_model, "xgboost_model")
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            joblib.dump(best_model, model_path)
            print(f"Model saved to {model_path}")

        # Plot
        plt.figure(figsize=(10, 6))
        plt.plot(y_test.values, label="Actual Prices", color="blue")
        plt.plot(y_pred, label="Predicted Prices", color="red", linestyle="--")
        plt.title("Actual vs Predicted Stock Prices")
        plt.xlabel("Time")
        plt.ylabel("Stock Price")
        plt.legend()
        plt.show()

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    processed_data_path = os.path.join("data", "processed_data", "aapl_processed_data.csv")
    model_path = os.path.join("models", "xgboost_model.pkl")
    train_model(processed_data_path, model_path)
