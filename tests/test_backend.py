"""Smoke checks for the model and files used by the primary dashboard."""

from src.rl.retail_env import observation, MULTIPLIERS, outcome
from backend import api
from backend.model_loader import load_model
from backend.schemas import PricingRequest


def test_dashboard_sources():
    assert api.api_shap_summary()
    assert api.api_backtest_summary()["static_revenue"] > 0
    validation = api.api_validation_summary()
    assert validation["retail_metrics"] and validation["instacart_metrics"]
    assert api.api_project_metrics()["forecast_mae"] > 0


def test_model_served_without_adjustment():
    model = load_model()
    assert model is not None
    prices = []
    for forecast, inventory in [(20, 80000), (75, 50000), (90, 20000)]:
        request = PricingRequest(base_price=100, inventory=inventory, forecast=forecast,
                                 day_of_week=2, remaining_steps=30)
        state = observation(**request.model_dump())
        action, _ = model.predict(state, deterministic=True)
        result = api.api_predict_price(request)
        assert result.raw_multiplier == result.adjusted_multiplier == MULTIPLIERS[action.item()]
        assert result.recommended_price == round(request.base_price * result.raw_multiplier, 2)
        prices.append(result.raw_multiplier)
    assert prices[0] < prices[1] < prices[2]


def test_stock_cap_and_input_bounds():
    assert observation(250, 175, -10, 7, 80).tolist() == [1, 1, 0, 1, 1]
    result = outcome(100, 90, 10, 2, 2)
    assert result["units_sold"] == 10
    assert result["stockout"] and result["inventory_remaining"] == 0
    assert result["profit"] < result["revenue"]
