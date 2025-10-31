from flask import Flask, request, jsonify
import joblib
import pandas as pd
import traceback

app = Flask(__name__)

# Load the trained XGBoost model
model = joblib.load("models/xgboost_model.pkl")

# Define the expected features (order must match training data)
FEATURES = ['Previous Close', 'Daily Return', 'Volume Change', '7-Day MA',
            '30-Day MA', 'RSI', 'Upper Band', 'Lower Band']

@app.route('/')
def home():
    return jsonify({"message": "XGBoost Stock Price Prediction API"}), 200

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ensure the incoming request is in JSON format
        if request.is_json:
            input_data = request.get_json()

            # Ensure all required features are present
            missing_features = [feature for feature in FEATURES if feature not in input_data]
            if missing_features:
                return jsonify({"error": f"Missing features: {', '.join(missing_features)}"}), 400

            # Create a DataFrame from the input data (ensuring correct order)
            df = pd.DataFrame([input_data])[FEATURES]

            # Model prediction
            prediction = model.predict(df)

            # Return the predicted stock price as JSON
            return jsonify({"predicted_price": float(prediction[0])})

        else:
            return jsonify({"error": "Request must be in JSON format"}), 400

    except Exception as e:
        # Return error message and traceback for debugging
        return jsonify({
            "error": str(e),
            "trace": traceback.format_exc()
        }), 500

if __name__ == '__main__':
    app.run(debug=True)
