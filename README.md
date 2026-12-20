# Retail sales forecasting and dynamic pricing

**When does a better sales forecast change the price a store should charge?** This project uses daily sales from one Rossmann store to forecast the next trading day, then compares pricing rules under different assumptions about stock and customer price sensitivity.

Across **120 trading days**, Ridge regression reduced mean absolute error by **14.0%** against the stronger of two simple baselines. In the pricing simulation, the advantage over the best fixed price ranged from **0.0% to 3.1%**. Those two results measure different things. The first uses recorded sales. The second depends on a hypothetical demand curve.

[Walk through one decision](WALKTHROUGH.md) · [Forecast scores](results/accuracy.csv) · [All pricing scenarios](results/pricing.csv) · [Source code](benchmark.py)

![Observed sales and next-day Ridge predictions at Store 1, March to July 2015. Dashed lines mark model refits.](results/forecast.svg)

## Run the benchmark

Use Python 3.11 or 3.12 from the repository root. The included sales history is enough to reproduce the analysis on a CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The command prints both tables and writes the CSVs and chart to `results/`.

## How well did the forecast work?

The benchmark reads only dates and observed sales from the [Store 1 export](data/processed/prophet_forecast.csv). It excludes five rows without observations, leaving 746 dates. The last 120 run from March 2 through July 25, 2015.

| Next trading day forecast | MAE ↓ | RMSE ↓ |
| --- | ---: | ---: |
| Repeat the previous trading day | 509.06 | 665.54 |
| Repeat the last observed matching weekday | 1,211.52 | 1,421.26 |
| **Ridge regression** | **437.57** | **553.43** |

MAE is the average absolute miss in the original sales scale. RMSE penalizes large misses more heavily. Ridge reduced MAE by about 71.5 sales units per day compared with the previous trading day.

The model uses lagged sales, trailing averages, weekday, proximity to the start or end of the month, and the gap since the last trading day. It assumes the trading calendar is known. Before each 30-observation block, the scaler and regression fit on earlier dates only. Each day the next prediction can use newly observed sales. This evaluates **one day ahead**, with four model fits over the evaluation period.

## What changes when stock is limited?

Each day the pricing rule compares 0.9×, 1.0×, 1.1× and 1.2× the reference price. It picks the multiplier with the highest predicted revenue, then scores that choice using the day's observed sales as a proxy for demand at 1.0×. Capacity resets daily.

**Simulated revenue difference against the best single fixed multiplier in hindsight**

| Daily capacity | Low sensitivity (0.5) | Medium (1.5) | High (2.5) |
| ---: | ---: | ---: | ---: |
| 3,500 | 0.00% | +1.48% | +3.10% |
| 4,500 | 0.00% | +2.15% | +2.21% |
| 6,000 | 0.00% | +0.86% | +0.69% |

At low sensitivity, the highest price wins every day. Even a perfect forecast would add no value in that setting. At higher sensitivity, the choice depends on how much inventory the store expects to sell.

Rossmann records store sales in monetary terms. This exercise treats their magnitude as a demand index. Capacity and revenue are therefore illustrative. Estimating actual profit would require product prices, quantities, costs, availability and evidence of how buyers respond to price changes.

## Explore the research prototypes

| Area | Entry points | What to look for |
| --- | --- | --- |
| Time series | [Prophet](prophet_forecaster.py), [PyTorch LSTM](lstm_forecaster.py), [ensemble](ensemble_forecaster.py) | Seasonal patterns and sequence models |
| Reinforcement learning | [Gymnasium environment](retail_env.py), [DQN and PPO training](train_agent.py) | How inventory and time influence a sequence of prices |
| Interpretability | [SHAP analysis](shap_analysis.py), [Streamlit](app.py) | Which inputs influence the agent's action scores |
| Web app | [FastAPI](backend/api.py), [React](frontend/src/App.tsx) | Explore the saved policy and benchmark results |

For the optional Streamlit demo, install `python -m pip install -r requirements-research.txt` and run `streamlit run app.py`. For the web version run `python -m uvicorn api:app --app-dir backend` from the root and run `npm ci` followed by `npm run dev` inside `frontend/`.

The research prototypes use separate evaluation setups. The original ensemble selects weights using evaluation errors, and the saved RL runs end on different days. Their outputs are exploratory. The benchmark above fits its own model and compares policies on identical dates.

## Data and attribution

The sales series comes from [Rossmann Store Sales on Kaggle](https://www.kaggle.com/competitions/rossmann-store-sales/data). For the original preprocessing workflow, obtain `train.csv` and `store.csv` under the [competition rules](https://www.kaggle.com/competitions/rossmann-store-sales/rules), put them in `data/raw/`, then run `python feature_engineering.py`. Regenerating the Prophet export changes the benchmark input and can change the scores. Use the committed export for the table above.

Optional external analyses use separately obtained Superstore and [Instacart](https://www.kaggle.com/competitions/instacart-market-basket-analysis/data) data. Each source retains its own terms. This repository grants no additional rights to third-party data.
