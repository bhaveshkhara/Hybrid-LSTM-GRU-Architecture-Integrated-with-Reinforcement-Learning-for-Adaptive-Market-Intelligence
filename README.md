
# Hybrid LSTM–GRU Architectures Integrated with Reinforcement Learning for Adaptive Market Intelligence

This project presents a complete AI-driven financial analysis system combining:

- **Hybrid LSTM–GRU deep learning forecasting models**,  
- **A2C Reinforcement Learning trading agents**, and  
- **A modern full-stack Web Prototype** (Flask backend + React frontend)  

to enable **adaptive market intelligence**, **predictive modeling**, and **automated trading signal generation** using the **Dow Jones Industrial Average (DJIA)** dataset.

---

## Project Highlights

- **Hybrid LSTM–GRU forecasting model**  
- **Reinforcement Learning trading agent (A2C)**  
- **Feature Engineering Pipeline**  
- **Web Application Prototype**  

---

## Project Structure

```
HybridLSTM_GRU_RL_MarketIntelligence/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── notebooks/
├── reports/
│   └── figures/
│
├── webapp/
│   ├── backend/
│   └── frontend/
│
├── requirements.txt
└── README.md
```

---

## Dataset

- **Source:** Yahoo Finance (via Kaggle)  
- **Index:** DJIA  
- **Time range:** April 2018 → March 2023  
- **Rows:** 1257  
- **Columns:** 7  

---

## Hybrid LSTM–GRU Model Summary

### Performance (Scaled Close)
- **MSE**: 0.002472  
- **MAE**: 0.036736  
- **R²**: 0.7438  
- **Adjusted R²**: 0.7424  
- **MAPE**: 4.04%  

![Prediction vs Actual](reports/figures/prediction_vs_actual.png)

---

## Reinforcement Learning Trading Agent (A2C)

### Results
- **Total Return**: +27.03%  
- **Sharpe Ratio**: 0.348  
- **Max Drawdown**: –37.09%  

![RL Equity Curve](reports/figures/a2c_withpred_vs_buyhold.png)

---

## Web Application Prototype

### Backend (Flask)
- `/api/train`  
- `/api/predict`  
- `/api/hybrid-chart`  
- `/api/rl-equity`

### Frontend (React)
- Real-time hybrid prediction  
- RL equity visualization  
- Dropdowns for Model Info & Interpretation  

---

## Installation

### 1. Clone
```
git clone https://github.com/bhaveshkhara/Hybrid-LSTM-GRU-Architecture-Integrated-with-Reinforcement-Learning-for-Adaptive-Market-Intelligence.git
cd HybridLSTM-GRU-RL-MarketIntelligence
```

### 2. Environment
```
conda activate market_intel_env
pip install -r requirements.txt
```

### 3. Run Backend
```
cd webapp/backend
python app.py
```

### 4. Run Frontend
```
cd webapp/frontend
npm install
npm start
```

---

## How to Use the Dashboard

1. Click **Train Model**  
2. View charts + metrics  
3. Click **Predict**  
4. View Buy/Sell/Hold decision  
5. Use dropdowns for explanations  

---

## Future Work

- Transformers  
- Multi-asset RL  
- Live data  
- Docker deployment  
- Explainability  

---

## License

MIT License.  

---


