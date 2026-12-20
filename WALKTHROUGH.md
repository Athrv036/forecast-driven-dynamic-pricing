# From yesterday's sales to today's price

Start with [benchmark.py](src/evaluation/benchmark.py). The four functions below tell the story.

## 1. Give the model only what the store knows

`load_sales` reads historical sales and ignores predictions already in the file. `make_features` turns the history into clues. For example, `shift().rolling(6).mean()` moves every sale forward one row before averaging. This keeps today's answer out of today's inputs.

## 2. Predict the next trading day

`forecast` combines these clues with Ridge regression. A regular linear model can put too much weight on any one of several similar signals, like yesterday's sales and a recent average. Ridge adds a penalty for large coefficients. Scaling the inputs first makes the penalty comparable across features.

On March 2, the previous trading day had sales of 5,289. Ridge predicted about 5,629. The recorded value was 5,942. The two absolute errors were 653 and 313. Average these misses over all 120 dates to get MAE for each method. One strong day alone tells us very little.

## 3. Choose a price before seeing the outcome

`simulate` assumes a 10% price increase reduces demand by 15% when sensitivity is 1.5. Suppose capacity is 4,500. For the March 2 forecast, use

```text
demand = forecast × max(0, 1 − sensitivity × (multiplier − 1))
revenue index = multiplier × min(capacity, demand)
```

| Price | Expected demand | Expected sales after cap | Revenue index |
| ---: | ---: | ---: | ---: |
| 0.9× | 6,473 | 4,500 | 4,050 |
| 1.0× | 5,629 | 4,500 | 4,500 |
| 1.1× | 4,785 | 4,500 | 4,950 |
| 1.2× | 3,940 | 3,940 | 4,728 |

The rule chooses 1.1×. A higher price would leave too much stock unsold according to the forecast. Now replace 5,629 with 5,942 to score the chosen price. We never observe what customers would actually have bought at 1.1×, so the pricing result is a simulation.

## 4. Explain the tradeoffs

**Why compare with simple rules?** Repeating yesterday is free. The 14.0% reduction in MAE tells us how much accuracy the model added on this sample. It says nothing about profit.

**Where does reinforcement learning fit?** The benchmark replenishes stock every day. The separate DQN prototype carries inventory forward, so selling now affects future options. DQN estimates the long-term reward of each price. PPO learns a policy for choosing actions. The replay gives each agent and fixed price the same sales path, initial inventory, shipments and time horizon.

**What would make this stronger?** Repeat the forecast evaluation across stores and seasons. Then estimate price sensitivity from product-level experiments and evaluate profit after costs. SHAP can help explain a model decision, but it cannot establish how customers react.

## 5. Follow a DQN decision

Use a base price of 100 on Wednesday with 30 days left. The three dashboard examples give the following deterministic predictions.

| Forecast index | Inventory | DQN multiplier | Price |
| ---: | ---: | ---: | ---: |
| 20 | 80,000 | 0.9× | 90 |
| 75 | 50,000 | 1.1× | 110 |
| 90 | 20,000 | 1.3× | 130 |

One forecast point represents 50 simulated units. The [observation function](src/rl/retail_env.py) divides price, forecast, stock, weekday and days left by 200, 150, 100,000, 6 and 60 respectively and clips each input to [0, 1]. The middle row becomes [0.5, 0.5, 0.5, 0.333, 0.5]. DQN scores nine prices and picks the highest score. The API applies that choice directly.

During training a quarter of days receive a simulated promotion on average. This increases the forecast by 25% up to the cap. Realized reference demand varies by ±10%. During replay the forecast comes from Ridge and actual sales provide the reference demand proxy. Both policies with forecasts see only predictions before choosing a price.

The simulator uses a linear demand response. Sensitivity equals 3.8 minus 4.9 times the normalized forecast, with another 0.18 reduction at weekends and a floor of 0.55. These are illustrative assumptions. The simulator limits sales to inventory and subtracts product cost (35% of reference price per unit sold), holding cost (0.05% per leftover unit) and a service penalty (12% per unmet unit). Dividing profit by reference price times 3,000 keeps rewards on a manageable scale. A discount factor of 0.1 favors near-term returns.

## 6. Diagnose a constant policy

Before retraining, the DQN chose 0.9× for all 500 seeded inputs. Scoring all nine actions in each state showed 0.9× was strictly optimal in just seven. The old reward favored 0.8× in 487 cases. The training forecasts were heavily smoothed and the old API divided demand by 100, sometimes exceeding the network's training range. Extra pricing rules then changed the displayed action.

The new training distribution covers a wider range of forecasts. Run `python -m pytest -q -s tests/test_actual_diversity.py` to inspect the seeded counts. Diversity detects a stuck policy. The matched profit comparison evaluates whether those choices help under the assumed economics.
