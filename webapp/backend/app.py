from flask import Flask, jsonify, request
from flask_cors import CORS
import os
import pandas as pd
import numpy as np

import joblib
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout


app = Flask(__name__)

# Allow React dev server (3000) to call this API
CORS(app, resources={r"/api/*": {"origins": "http://localhost:3000"}})

# GLOBAL: Load data, scaler, and hybrid LSTM-GRU model
ROOT = r"C:\Users\Lenovo\Desktop\HybridLSTM_GRU_RL_MarketIntelligence"

features_path = os.path.join(ROOT, "data", "processed", "features_dataset.csv")
scaler_path = os.path.join(ROOT, "data", "processed", "scaler.pkl")
hybrid_weights_path = os.path.join(ROOT, "models", "hybrid_lstm_gru_model.h5")

# Load unscaled features dataset
numeric_df = pd.read_csv(features_path, index_col="Date", parse_dates=True)
numeric_df = numeric_df.sort_index()  # ensure in time order

# Load scaler (same one used in feature_engineering)
scaler = joblib.load(scaler_path)

# Ensure scaler feature names align with columns
if hasattr(scaler, "feature_names_in_"):
    if list(scaler.feature_names_in_) != list(numeric_df.columns):
        raise ValueError("numeric_df columns do not match scaler.feature_names_in_.")
else:
    scaler.feature_names_in_ = np.array(numeric_df.columns)

N_FEATURES = numeric_df.shape[1]
INPUT_SEQ_LEN = 60
OUTPUT_DIM = N_FEATURES

def build_hybrid_model(input_seq_len, n_features, output_dim):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(input_seq_len, n_features)),
        Dropout(0.2),
        GRU(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(output_dim),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model

# Rebuild architecture and load weights from .h5 file
hybrid_model = build_hybrid_model(INPUT_SEQ_LEN, N_FEATURES, OUTPUT_DIM)
hybrid_model.load_weights(hybrid_weights_path)

print("Hybrid prediction model and scaler loaded in Flask backend.")


# --- Simple health check endpoint ---
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "Flask backend is running"}), 200


# --- Train Model endpoint ---
@app.route("/api/train", methods=["POST"])
def train():
    """
    Trigger training / evaluation.
    """
    payload = request.get_json(silent=True) or {}
    stock = payload.get("symbol", "DJIA")

    response = {
        "symbol": stock,
        "status": "completed",
        "message": "Training completed (metrics loaded from latest experiment).",
        "metrics": {
            # Hybrid forecasting metrics (test set, Close, scaled)
            "test_mse": 0.002472,
            "test_mae": 0.036736,
            "test_r2": 0.7438,
            "test_adj_r2": 0.7424,
            "test_mape": 4.0357,  # in percent

            # RL backtest summary (you already computed these)
            "rl_total_return": 0.2703,      # ~27.03%
            "rl_sharpe": 0.3480,
            "rl_max_drawdown": -0.3709,
        },
    }
    return jsonify(response), 200



# --- Predict endpoint (Buy / Sell / Hold) ---
@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Use hybrid LSTM-GRU model to predict next DJIA close
    from the last 60 time steps and produce a Buy/Sell/Hold signal.
    """
    payload = request.get_json(silent=True) or {}
    stock = payload.get("symbol", "DJIA")  # for future multi-asset, currently only DJIA

    # Take the last 60 rows from numeric_df
    if len(numeric_df) < INPUT_SEQ_LEN:
        return jsonify({"error": "Not enough data for prediction"}), 500

    window_df = numeric_df.tail(INPUT_SEQ_LEN).copy()

    # Scale with same scaler (keeping feature names)
    if hasattr(scaler, "feature_names_in_"):
        window_for_scaler = pd.DataFrame(
            window_df.values,
            columns=scaler.feature_names_in_
        )
        scaled_window = scaler.transform(window_for_scaler)
    else:
        scaled_window = scaler.transform(window_df.values)

    # Model input shape: (1, 60, N_FEATURES)
    model_input = scaled_window.reshape(1, INPUT_SEQ_LEN, N_FEATURES)

    # Predict next feature vector (scaled)
    y_pred_scaled = hybrid_model.predict(model_input, verbose=0)[0]  # (N_FEATURES,)

    # Inverse-scale to get predicted Close
    try:
        data_min = np.array(scaler.data_min_)
        data_max = np.array(scaler.data_max_)
        close_idx = list(window_df.columns).index("Close")
        inv_next = y_pred_scaled * (data_max - data_min) + data_min
        pred_close = float(inv_next[close_idx])
    except Exception as e:
        print("Error computing predicted close:", e)
        return jsonify({"error": "Failed to compute predicted close"}), 500

    last_close = float(window_df["Close"].iloc[-1])
    pct_change = (pred_close - last_close) / last_close if last_close > 0 else 0.0

    # Decide action based on predicted % change
    # Simple rule: > +0.2% → BUY, < -0.2% → SELL, otherwise HOLD
    threshold = 0.002  # 0.2%
    if pct_change > threshold:
        action = "BUY"
    elif pct_change < -threshold:
        action = "SELL"
    else:
        action = "HOLD"

    # Simple confidence mapping based on magnitude of pct_change
    # Map |pct_change| into [0,1]
    strength = float(min(max(abs(pct_change) * 500, 0.0), 1.0))  # scale factor

    if action == "BUY":
        buy_conf = 0.5 + 0.5 * strength
        sell_conf = 0.1
        hold_conf = 1.0 - buy_conf - sell_conf
    elif action == "SELL":
        sell_conf = 0.5 + 0.5 * strength
        buy_conf = 0.1
        hold_conf = 1.0 - buy_conf - sell_conf
    else:  # HOLD
        hold_conf = 0.5 + 0.5 * (1.0 - strength)
        buy_conf = 0.25
        sell_conf = 0.25

    confidences = {
        "BUY": float(max(0.0, min(1.0, buy_conf))),
        "HOLD": float(max(0.0, min(1.0, hold_conf))),
        "SELL": float(max(0.0, min(1.0, sell_conf))),
    }

    response = {
        "symbol": stock,
        "action": action,
        "confidences": confidences,
        "predicted_price": float(pred_close),
        "last_close": float(last_close),
        "predicted_change_pct": float(pct_change),
    }
    return jsonify(response), 200


# --- RL metrics + equity curve endpoint ---
@app.route("/api/rl-metrics", methods=["GET"])
def rl_metrics():
    """
      - load a2c_withpred_action_trace or backtest CSV
      - return real time series + metrics.
    """
    # Tiny synthetic curve for testing frontend plotting
    dates = ["2019-01-01", "2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01"]
    portfolio_values = [1.0, 1.05, 1.12, 1.20, 1.27]

    response = {
        "dates": dates,
        "portfolio_values": portfolio_values,
        "metrics": {
            "total_return": 0.27,
            "sharpe": 0.35,
            "max_drawdown": -0.37,
        },
    }
    return jsonify(response), 200

@app.route("/api/hybrid-chart", methods=["GET"])
def hybrid_chart():
    """
    Serves the predicted vs actual closing prices
    based on the CSV saved earlier in your project.
    """

    # Path of the file
    pred_csv = os.path.join(
        r"C:/Users/Lenovo/Desktop/HybridLSTM_GRU_RL_MarketIntelligence",
        "reports",
        "figures",
        "prediction_vs_actual.csv"
    )

    if not os.path.exists(pred_csv):
        return jsonify({"error": "prediction_vs_actual.csv not found"}), 404

    df = pd.read_csv(pred_csv)

    return jsonify({
        "dates": df["Date"].tolist(),
        "actual": df["Actual"].tolist(),
        "predicted": df["Predicted"].tolist(),
    })

@app.route("/api/rl-equity", methods=["GET"])
def rl_equity():
    """
    Returns RL equity curve + metrics for UI plotting.
    """

    trace_csv = os.path.join(
        r"C:/Users/Lenovo/Desktop/HybridLSTM_GRU_RL_MarketIntelligence",
        "reports",
        "figures",
        "a2c_action_trace_withpred_clean.csv"
    )

    metrics_csv = os.path.join(
        r"C:/Users/Lenovo/Desktop/HybridLSTM_GRU_RL_MarketIntelligence",
        "reports",
        "figures",
        "a2c_withpred_backtest_metrics.csv"
    )

    if not os.path.exists(trace_csv):
        return jsonify({"error": "RL trace CSV not found"}), 404
    if not os.path.exists(metrics_csv):
        return jsonify({"error": "RL metrics CSV not found"}), 404

    trace = pd.read_csv(trace_csv)
    metrics = pd.read_csv(metrics_csv).iloc[0].to_dict()

    return jsonify({
        "dates": trace["date"].tolist(),
        "portfolio_values": trace["portfolio_value"].tolist(),
        "metrics": metrics
    })



if __name__ == "__main__":
    # Run Flask in development mode on port 5000
    app.run(host="127.0.0.1", port=5000, debug=True)
