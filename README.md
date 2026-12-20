# Retail sales forecasting and dynamic pricing

**When does a better sales forecast change the price a store should charge?** This project uses daily sales from one Rossmann store to forecast the next trading day, then compares pricing rules under different assumptions about stock and customer price sensitivity.

Across **120 trading days**, Ridge regression reduced mean absolute error by **14.0%** against the stronger of two simple baselines. In the pricing simulation, the advantage over the best fixed price ranged from **0.0% to 3.1%**. Those two results measure different things. The first uses recorded sales. The second depends on a hypothetical demand curve.

[Walk through one decision](WALKTHROUGH.md) · [Forecast scores](results/accuracy.csv) · [All pricing scenarios](results/pricing.csv) · [Source code](src/evaluation/benchmark.py)

![Observed sales and next-day Ridge predictions at Store 1, March to July 2015. Dashed lines mark model refits.](results/forecast.svg)

## Primary app · React and FastAPI

Use Python 3.11 or 3.12 and Node.js 22.12+ or 24. Start in the repository root. The saved model and summary files are included.

**Terminal 1** · Create a virtual environment and launch the API.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. Open [API docs](http://127.0.0.1:8000/docs) to try the prediction endpoint.

**Terminal 2** · Start the frontend from the repository root.

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

Open [the dashboard](http://127.0.0.1:5173) and try Overstock, Balanced and High Demand. The API returns the DQN's highest scoring price directly. Both multiplier fields carry that same value for client compatibility. If the model is unavailable, the API reports an error.

## Dynamic pricing results

The DQN used **all nine multipliers** over [500 seeded market states](tests/test_actual_diversity.py). On the narrower Store 1 replay it chose four prices, from 1.1× through 1.5×. The same model serves the dashboard.

| Policy | Simulated revenue | Simulated profit | Profit vs 1.0× |
| --- | ---: | ---: | ---: |
| Fixed 1.0× | 26,410,100 | 17,085,217 | — |
| Fixed 1.2× | 26,297,280 | 18,479,848 | +8.16% |
| DQN with forecast | 26,747,940 | 19,320,751 | +13.08% |
| PPO with forecast | 26,335,920 | 19,159,172 | +12.14% |
| DQN without forecast | 26,157,900 | 17,498,855 | +2.42% |

[Full comparison](data/processed/backtest_results.csv) · [Action counts](reports/policy_summary.csv) · [SHAP scores](reports/shap/feature_importance.csv)

![Cumulative scaled profit over the same 60 trading days](reports/figures/reward_comparison.png)

All five policies saw the final 60 dates of the [walk-forward Ridge series](results/rl_inputs.csv), May 15 to July 25, 2015. Each started with 50,000 units, a reference price of 100 and a shipment of 30,000 units every seven trading days up to a 100,000-unit cap. No policy ran out of stock on this path. The DQN improved simulated revenue by **1.28%** and simulated profit by **13.08%** against fixed 1.0×. Costs and price response are assumptions. One store, one training seed and one replay cannot establish real-world gains or a reliable advantage over PPO.

The agents trained for 32,768 steps each on synthetic markets with seed 42. The forecast-blind DQN omits only the forecast input. The [walkthrough](WALKTHROUGH.md) explains the reward, training distribution and how the RL replay differs from the simpler daily experiment below.

## Reproduce the benchmark

In an activated virtual environment at the repository root, run

```bash
python -m pip install -r requirements.txt
python -m src.evaluation.benchmark
```

This CPU workflow reads the included sales history and writes three CSVs and a chart to `results/`. It requires neither server.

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
| Time series | [Prophet](src/forecasting/prophet_forecaster.py), [PyTorch LSTM](src/forecasting/lstm_forecaster.py), [ensemble](src/forecasting/ensemble_forecaster.py) | Seasonal patterns and sequence models |
| Reinforcement learning | [Gymnasium environment](src/rl/retail_env.py), [DQN and PPO training](src/rl/train_agent.py) | How inventory and time influence a sequence of prices |
| Interpretability | [SHAP analysis](src/evaluation/shap_analysis.py), [Streamlit](app.py) | Which inputs influence the agent's action scores |
| Web app | [FastAPI](backend/api.py), [React](frontend/src/App.tsx) | Explore the saved policy and benchmark results |

### Research environment and legacy Streamlit UI

From the repository root with the virtual environment active, run

```bash
python -m pip install -r requirements-research.txt
python -m pytest -q tests
python -m streamlit run app.py
```

Streamlit loads the saved policy and local CSVs directly. It shares observation scaling with training and FastAPI. The React app uses FastAPI. To build React for production, run `npm run build` inside `frontend/`.

Tests check loader data, raw model parity, stock constraints, action diversity and a scenario chart. Run `python -m tests.test_actual_diversity` to see action counts, `python -m tests.test_model_actions` for five examples or `python -m tests.scenario_pricing_test` to refresh the scenario chart.

### Repository layout

```text
src/
  forecasting/   Feature preparation, Prophet, LSTM and ensemble
  rl/            Gymnasium environment and agent training
  evaluation/    Benchmark, reports, backtesting, SHAP and validation
  paths.py       Shared repository root
backend/         FastAPI endpoints, pricing rules and artifact loaders
frontend/        React and TypeScript dashboard
tests/           Model diagnostics and API smoke checks
data/processed/  Forecast series and historical backtest data
models/          Saved agents, LSTM and scaler
reports/         Research figures, validation summaries and SHAP data
results/         Reproducible Ridge benchmark outputs
notebooks/       Exploratory analysis
app.py           Legacy Streamlit demo
```

### Rebuild the saved policies and reports

From the repository root, in the research environment, run the following commands. They overwrite the saved models and reports.

```bash
python -m src.evaluation.generate_reports
python -m src.rl.train_agent
python -m src.evaluation.backtest_results
python -m src.evaluation.shap_analysis
python -m tests.scenario_pricing_test
python -m pytest -q -s tests/test_actual_diversity.py
```

The report entry point runs the Ridge benchmark. The legacy ensemble uses evaluation errors to select weights and combines undated LSTM rows with Prophet dates by position. The RL comparison uses Ridge predictions paired with observed sales by date.

## Data and attribution

The sales series comes from [Rossmann Store Sales on Kaggle](https://www.kaggle.com/competitions/rossmann-store-sales/data). For the original preprocessing workflow, obtain `train.csv` and `store.csv` under the [competition rules](https://www.kaggle.com/competitions/rossmann-store-sales/rules), put them in `data/raw/`, then run `python -m src.forecasting.feature_engineering`. Regenerating the Prophet export changes the benchmark input and can change the scores. Use the committed export for the table above.

Optional external analyses use separately obtained Superstore and [Instacart](https://www.kaggle.com/competitions/instacart-market-basket-analysis/data) data. Each source retains its own terms. This repository grants no additional rights to third-party data.


To rebuild the optional Prophet and LSTM experiments, run the following after preprocessing. These commands replace saved artifacts. The benchmark above uses the committed export.

```bash
python -m src.forecasting.prophet_forecaster
python -m src.forecasting.lstm_forecaster
python -m src.forecasting.ensemble_forecaster
```

The optional `python -m src.evaluation.external_validation` uses `data/external/stores_sales_forecasting.csv` and `data/external/orders.csv`. It generates synthetic inputs for missing files and overwrites validation summaries. Treat those runs as demonstrations.

## License

The original project code is available under the [MIT License](LICENSE). Third-party datasets and dependencies retain their own terms.
