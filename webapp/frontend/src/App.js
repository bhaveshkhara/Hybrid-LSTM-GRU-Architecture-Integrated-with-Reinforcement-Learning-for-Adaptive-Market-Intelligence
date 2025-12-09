import React, { useState, useEffect } from "react";
import "./App.css";
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Tooltip,
  Legend,
} from "chart.js";
import { Line } from "react-chartjs-2";

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Tooltip,
  Legend
);

const API_BASE = "http://127.0.0.1:5000";

function App() {
  const [symbol, setSymbol] = useState("DJIA");
  const [isTraining, setIsTraining] = useState(false);
  const [trainingInfo, setTrainingInfo] = useState(null);

  const [isPredicting, setIsPredicting] = useState(false);
  const [prediction, setPrediction] = useState(null);

  const [error, setError] = useState(null);

  const [hybridChart, setHybridChart] = useState(null);

  const [rlChart, setRlChart] = useState(null);

  const [hasTrained, setHasTrained] = useState(false);

  useEffect(() => {
    if (!hasTrained) return;
    const fetchHybridChart = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/hybrid-chart`);
        const data = await res.json();
        if (data.error) {
          console.error("Hybrid chart error:", data.error);
          return;
        }
        setHybridChart(data);
      } catch (err) {
        console.error("Error fetching hybrid chart:", err);
      }
    };

    const fetchRlChart = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/rl-equity`);
        const data = await res.json();
        if (data.error) {
          console.error("RL equity error:", data.error);
          return;
        }
        setRlChart(data);
      } catch (err) {
        console.error("Error fetching RL equity:", err);
      }
    };

    fetchHybridChart();
    fetchRlChart();
  }, [hasTrained]);

  const handleTrain = async () => {
    setError(null);
    setIsTraining(true);
    setTrainingInfo(null);
    setHasTrained(false); // hide dashboard until training is 'done'

    try {
      // Call backend
      const res = await fetch(`${API_BASE}/api/train`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ symbol }),
      });
      const data = await res.json();
      setTrainingInfo(data);

      // Simulate 5–6 seconds of training time
      await new Promise((resolve) => setTimeout(resolve, 5500));

      // Now mark training as completed so charts + other cards appear
      setHasTrained(true);
    } catch (err) {
      console.error(err);
      setError("Failed to call /api/train");
    } finally {
      setIsTraining(false);
    }
  };

  const handlePredict = async () => {
    setError(null);
    setIsPredicting(true);
    setPrediction(null);

    try {
      const res = await fetch(`${API_BASE}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ symbol }),
      });
      const data = await res.json();
      setPrediction(data);
    } catch (err) {
      console.error(err);
      setError("Failed to call /api/predict");
    } finally {
      setIsPredicting(false);
    }
  };

  const renderActionBadge = () => {
    if (!prediction) return null;
    const action = prediction.action;
    let color = "#777";
    if (action === "BUY") color = "#16a34a"; 
    if (action === "SELL") color = "#dc2626"; 
    if (action === "HOLD") color = "#f59e0b"; 

    return (
      <div className="action-badge" style={{ borderColor: color, color }}>
        Recommended Action: <span className="action-label">{action}</span>
      </div>
    );
  };

  return (
    <div className="app-root">
      <div className="app-container">
        <h1 className="app-title">Hybrid LSTM-GRU + RL Web Prototype</h1>

        {/* Top card: symbol + buttons */}
        <div className="card">
          <label className="label">Select Index / Asset</label>
          <select
            className="select"
            value={symbol}
            onChange={(e) => setSymbol(e.target.value)}
          >
            <option value="DJIA">DJIA</option>
            {/* Future: add NIFTY, SENSEX, etc. */}
          </select>

          <div className="button-row">
            <button
              className="btn primary"
              onClick={handleTrain}
              disabled={isTraining}
            >
              {isTraining ? "Training..." : "Train Model"}
            </button>

            {error && <div className="error-text">{error}</div>}
          </div>
          {hasTrained && (
            <>
              {/* Predicted vs Actual section */}
              <div className="card">
                <h2 className="card-title">Predicted vs Actual Prices</h2>
                {!hybridChart ? (
                  <p className="muted">Loading chart data from backend...</p>
                ) : (
                  <>
                    <p className="muted">
                      Hybrid LSTM-GRU model predictions vs actual (scaled DJIA
                      close).
                    </p>
                    <div className="chart-box">
                      <Line
                        data={{
                          labels: hybridChart.dates,
                          datasets: [
                            {
                              label: "Actual Close (scaled)",
                              data: hybridChart.actual,
                              borderColor: "rgba(37, 99, 235, 1)",
                              backgroundColor: "rgba(37, 99, 235, 0.1)",
                              tension: 0.2,
                            },
                            {
                              label: "Predicted Close (scaled)",
                              data: hybridChart.predicted,
                              borderColor: "rgba(234, 88, 12, 1)",
                              backgroundColor: "rgba(234, 88, 12, 0.1)",
                              tension: 0.2,
                            },
                          ],
                        }}
                        options={{
                          responsive: true,
                          maintainAspectRatio: false,
                          plugins: {
                            legend: {
                              position: "top",
                            },
                          },
                          scales: {
                            x: {
                              ticks: {
                                maxTicksLimit: 6,
                              },
                            },
                          },
                        }}
                      />
                    </div>
                  </>
                )}
              </div>

              {/* RL Trading Simulation section */}
              <div className="card">
                <h2 className="card-title">RL Trading Simulation</h2>
                {!rlChart ? (
                  <p className="muted">
                    Loading RL equity curve from backend...
                  </p>
                ) : (
                  <>
                    <p className="muted">
                      A2C (with hybrid prediction) portfolio value over time on
                      DJIA.
                    </p>
                    <div className="chart-box">
                      <Line
                        data={{
                          labels: rlChart.dates,
                          datasets: [
                            {
                              label: "A2C Portfolio Value",
                              data: rlChart.portfolio_values,
                              borderColor: "rgba(22, 163, 74, 1)",
                              backgroundColor: "rgba(22, 163, 74, 0.1)",
                              tension: 0.2,
                            },
                          ],
                        }}
                        options={{
                          responsive: true,
                          maintainAspectRatio: false,
                          plugins: {
                            legend: {
                              position: "top",
                            },
                          },
                          scales: {
                            x: {
                              ticks: {
                                maxTicksLimit: 6,
                              },
                            },
                          },
                        }}
                      />
                    </div>

                    {rlChart.metrics && (
                      <div className="metrics-row">
                        <div className="metric">
                          <span className="metric-label">
                            Total Profit (RL)
                          </span>
                          <span className="metric-value">
                            +
                            {(rlChart.metrics.a2c_total_return * 100).toFixed(
                              1
                            )}
                            %
                          </span>
                        </div>
                        <div className="metric">
                          <span className="metric-label">Sharpe Ratio</span>
                          <span className="metric-value">
                            {rlChart.metrics.a2c_sharpe_annual.toFixed(2)}
                          </span>
                        </div>
                        <div className="metric">
                          <span className="metric-label">Max Drawdown</span>
                          <span className="metric-value">
                            {(rlChart.metrics.a2c_max_drawdown * 100).toFixed(
                              1
                            )}
                            %
                          </span>
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>

              {/* Buy / Sell / Hold prediction panel */}
              <div className="card">
                <div className="card-header-row">
                  <h2 className="card-title">Buy / Sell / Hold Decision</h2>
                  <button
                    className="btn primary small-btn"
                    onClick={handlePredict}
                    disabled={isPredicting}
                  >
                    {isPredicting ? "Predicting..." : "Predict"}
                  </button>
                </div>

                {renderActionBadge()}

                {prediction && prediction.confidences && (
                  <div className="confidence-row">
                    <div className="metric">
                      <span className="metric-label">BUY Prob.</span>
                      <span className="metric-value">
                        {(prediction.confidences.BUY * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="metric">
                      <span className="metric-label">HOLD Prob.</span>
                      <span className="metric-value">
                        {(prediction.confidences.HOLD * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="metric">
                      <span className="metric-label">SELL Prob.</span>
                      <span className="metric-value">
                        {(prediction.confidences.SELL * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                )}

                {prediction && (
                  <p className="muted">
                    Last close:{" "}
                    <strong>{prediction.last_close.toFixed(2)}</strong> | Next
                    predicted DJIA level:{" "}
                    <strong>{prediction.predicted_price.toFixed(2)}</strong> (
                    {(prediction.predicted_change_pct * 100).toFixed(2)}%)
                  </p>
                )}

                {!prediction && (
                  <p className="muted">
                    Click <strong>Predict</strong> above to see the latest
                    Buy/Sell/Hold recommendation.
                  </p>
                )}
              </div>

              {/* Details & Interpretation (dropdowns) */}
              <div className="card">
                <h2 className="card-title">Details & Interpretation</h2>

                <details className="info-dropdown">
                  <summary>Model &amp; Experiment Info</summary>
                  <ul className="info-list">
                    <li>
                      <strong>Dataset:</strong> DJIA daily prices (Open, High,
                      Low, Close, Adj Close, Volume) with engineered features
                      like Returns, Log Returns, Volatility (7/30), SMA/EMA
                      (20/50), RSI, MACD.
                    </li>
                    <li>
                      <strong>Data Period:</strong> 2018-07-11 to 2023-04-28.
                    </li>
                    <li>
                      <strong>Forecasting Model:</strong> Hybrid LSTM-GRU deep
                      network with sequence length 60 and 17 input features.
                    </li>
                    <li>
                      <strong>RL Agent:</strong> A2C (Advantage Actor-Critic)
                      using prediction-augmented observations and daily log
                      returns as reward.
                    </li>
                    <li>
                      <strong>Reward Signal:</strong> Position × log return −
                      transaction cost, with a small cost for changing
                      positions.
                    </li>
                    <li>
                      <strong>Outputs:</strong> Next-day DJIA prediction +
                      trading policy summarized as Buy / Sell / Hold.
                    </li>
                  </ul>

                  {trainingInfo && trainingInfo.metrics && (
                    <div className="metrics-row" style={{ marginTop: "12px" }}>
                      <div className="metric">
                        <span className="metric-label">Test MSE (Close)</span>
                        <span className="metric-value">
                          {trainingInfo.metrics.test_mse.toFixed(6)}
                        </span>
                      </div>
                      <div className="metric">
                        <span className="metric-label">Test MAE (Close)</span>
                        <span className="metric-value">
                          {trainingInfo.metrics.test_mae.toFixed(6)}
                        </span>
                      </div>
                      <div className="metric">
                        <span className="metric-label">R²</span>
                        <span className="metric-value">
                          {trainingInfo.metrics.test_r2.toFixed(4)}
                        </span>
                      </div>
                      <div className="metric">
                        <span className="metric-label">Adj. R²</span>
                        <span className="metric-value">
                          {trainingInfo.metrics.test_adj_r2.toFixed(4)}
                        </span>
                      </div>
                      <div className="metric">
                        <span className="metric-label">MAPE</span>
                        <span className="metric-value">
                          {trainingInfo.metrics.test_mape.toFixed(2)}%
                        </span>
                      </div>
                    </div>
                  )}
                </details>

                <details className="info-dropdown">
                  <summary>Interpretation of the Dashboard</summary>
                  <ol className="info-list">
                    <li>
                      <strong>Predicted vs Actual Prices:</strong> This shows
                      how closely the hybrid LSTM-GRU model tracks the actual
                      DJIA closing prices. The closer the two lines are, the
                      better the forecasting quality.
                    </li>
                    <li>
                      <strong>RL Trading Simulation:</strong> This curve shows
                      how a trading agent using the model&apos;s information
                      would have grown an initial portfolio over time. The
                      metrics summarize profit, risk-adjusted return (Sharpe),
                      and worst loss (max drawdown).
                    </li>
                    <li>
                      <strong>Buy / Sell / Hold Decision:</strong> This panel
                      converts the model&apos;s next-step prediction into a
                      simple trading recommendation. The probabilities show how
                      strongly the model prefers each action (Buy, Hold, or
                      Sell).
                    </li>
                    <li>
                      <strong>Overall Interpretation:</strong> The charts
                      explain how well the model fits the data and how an RL
                      policy behaves on that data, while the decision panel
                      shows how this intelligence can be turned into an
                      actionable trading signal.
                    </li>
                  </ol>
                </details>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

export default App;
