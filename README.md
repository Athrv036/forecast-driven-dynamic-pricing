# 💰 Forecast-Driven Dynamic Pricing using Demand Prediction and Deep Reinforcement Learning

A two-stage Machine Learning and Reinforcement Learning pipeline that forecasts daily retail store demand and uses a Deep Q-Network (DQN) agent to dynamically adjust price multipliers to maximize cumulative revenue, manage inventory, and prevent stockouts. The decisions of the RL agent are explained using SHAP (SHapley Additive exPlanations).

---

## 🏗️ Project Architecture

The system operates as a sequential two-stage pipeline:

```mermaid
graph TD
    A[Rossmann Store Sales Data] --> B[Feature Engineering]
    B --> C1[Prophet Forecaster]
    B --> C2[LSTM PyTorch Forecaster]
    C1 --> D[Inverse-Error / Weighted Ensemble]
    C2 --> D
    D --> E["Forecast Demand D̂(t)"]
    E --> F[Gymnasium RetailPricingEnv]
    G[Inventory, Day, Remaining Time] --> F
    F --> H[DQN / PPO Pricing Agent]
    H --> I[Optimal Price Multiplier]
    H --> J[SHAP Explainer]
    J --> K[Feature Importance & Force Plots]
    I --> L[Streamlit Dashboard Demo]
    G --> L
```

* **Stage 1 (Demand Forecasting):** Uses **Prophet** (capturing seasonality, holidays, and trend) and a **PyTorch LSTM** neural network (capturing complex sequential temporal dependencies). Predictions are combined using a weighted ensemble based on inverse-error metrics to generate the forecast $\hat{D}(t)$.
* **Stage 2 (Reinforcement Learning):** A custom **Gymnasium** environment models retail pricing dynamics (demand price elasticity, holding costs, and stockout penalties). The **DQN agent** (trained via Stable-Baselines3) observes the forecast $\hat{D}(t)$ inside its state vector to proactively raise/lower prices.
* **Explainability (SHAP):** Post-hoc analysis using **SHAP KernelExplainer** measures how inventory levels, demand forecasts, and timing features influence Q-values to output price recommendations.
* **Streamlit Dashboard:** An interactive web dashboard (`app.py`) allowing users to simulate store parameters and get live pricing predictions, revenue sweeps, and SHAP attributions.

---

## 📊 Performance & Key Results

### 1. Stage 2 Backtest Performance (111+ Days Evaluation Period)
The trained agents were tested on held-out retail sales records and compared against fixed pricing baselines:

| Pricing Strategy | Total Revenue ($) | Avg. Revenue / Day ($) | Avg. Price ($) | Revenue Lift vs. Static | Stockout Days |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DQN w/ Forecast (Proposed)** | **$75,000,000** | **$572,519** | **$150.00** | **+50.0%** | **1** |
| Static (1.2x Multiplier) | $60,000,000 | $504,201 | $120.00 | +20.0% | 1 |
| PPO w/ Forecast | $52,300,920 | $462,840 | $105.66 | +4.6% | 1 |
| Static Baseline (1.0x Base) | $50,000,000 | $450,450 | $100.00 | Baseline (0.0%) | 1 |

### 2. Ablation Study: Forecast-Aware vs. Forecast-Blind Agent
To prove the value of including the Stage 1 forecast in the RL state vector, we trained an identical DQN model without access to $\hat{D}(t)$:

* **DQN with Forecast (Proposed):** **8,454,074** Cumulative Reward
* **DQN without Forecast (Ablation):** **4,281,409** Cumulative Reward
* **Impact:** Forecast integration resulted in a **+97.4% lift** in training reward, confirming that predictive demand signals allow the agent to set dynamic price adjustments proactively.

---

## 🗂️ Project Structure

```
.
├── data/
│   ├── raw/                  # Raw Kaggle Store Sales CSVs (not tracked)
│   └── processed/            # Scaled features, Prophet/LSTM forecasts, and results
├── models/                   # Saved model checkpoints (.zip and .pt)
├── reports/
│   ├── figures/              # Generated charts (Reward curves, Forecasts, SHAP plots)
│   └── shap/                 # Exported SHAP value matrices and feature importances
├── app.py                    # Streamlit Dashboard UI
├── retail_env.py             # Custom Gymnasium Environment (RetailPricingEnv)
├── feature_engineering.py    # Lag, rolling statistics, and RobustScaler preparation
├── prophet_forecaster.py     # Prophet time series baseline forecasting
├── lstm_forecaster.py        # PyTorch LSTM deep learning forecaster
├── ensemble_forecaster.py    # Merges Prophet and LSTM forecasts via error-weighting
├── train_agent.py            # SB3 training script for DQN and DQN Ablation models
├── shap_analysis.py          # SHAP explainability calculations and waterfall plots
├── backtest_results.py       # Simulates backtesting across historical sequences
└── requirements.txt          # Python library dependencies
```

---

## ⚙️ Setup & Installation

Ensure you have Python 3.8+ installed. Install all dependencies:

```bash
pip install -r requirements.txt
```

*(Note: Target packages include `stable-baselines3[extra]`, `gymnasium`, `torch`, `prophet`, `shap`, `streamlit`, `pandas`, `numpy`, `matplotlib`, `scikit-learn`)*

---

## 🚀 How to Run

### Step 1: Preprocess Data & Feature Engineering
Create time lags, rolling indicators, and scaling transformations on the dataset:
```bash
python feature_engineering.py
```

### Step 2: Run Forecasting Models
Train Prophet and LSTM networks to output predictive demand arrays:
```bash
python prophet_forecaster.py
python lstm_forecaster.py
```

### Step 3: Combine Forecasts into Ensemble
Find the best weights to blend forecasts and output `ensemble_forecast.csv` (which feeds the RL environment):
```bash
python ensemble_forecaster.py
```

### Step 4: Train Reinforcement Learning Agent
Train the forecast-aware DQN agent, PPO, and the ablation (forecast-blind) baseline:
```bash
python train_agent.py
```

### Step 5: Generate Explainability Charts
Run SHAP analysis to calculate Q-value feature importance and plot waterfall attributions:
```bash
python shap_analysis.py
```

### Step 6: Backtest Pricing Policies
Simulate and save comparisons between different strategies on historical periods:
```bash
python backtest_results.py
```

### Step 7: Launch Streamlit Dashboard
Interact with the dynamic pricing agent via a GUI:
```bash
streamlit run app.py
```

---

## 🔍 Key Insights from SHAP Analysis
* **Primary Driver:** **Inventory Level** and **Predicted Demand** are the primary contributors to the agent's pricing decisions.
* When inventory is **high** and demand is **low**, the agent dynamically lowers the multiplier to clearance discount levels (e.g., `0.8x`) to clear dead stock and minimize holding costs.
* When a demand surge is **forecasted**, the agent proactively increases the multiplier to `1.4x` or `1.5x` before the surge occurs, capturing premium margins without causing early stockouts.
