# Evaluation artifacts

The [reproduction commands](../README.md#rebuild-the-saved-policies-and-reports) regenerate the Ridge inputs, agent checkpoints, backtest, SHAP explanations and scenario chart.

- [Policy counts](policy_summary.csv) cover the same 60 trading days as the [simulation metrics](../data/processed/backtest_results.csv). Total reward equals simulated profit divided by 300,000 at the replay base price.
- [SHAP importance](shap/feature_importance.csv) averages absolute contributions to nine DQN action scores on 30 sampled synthetic states. The [scenario chart](figures/scenario_pricing_behavior.png) uses five hand-selected inputs.
- The external summaries and exploratory plots describe separate datasets. They do not evaluate pricing returns.
