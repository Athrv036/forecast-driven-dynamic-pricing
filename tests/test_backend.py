"""Smoke checks for the model and files used by the primary dashboard."""

from backend import api
from backend.model_loader import load_model
from backend.schemas import PricingRequest


def test_dashboard_sources():
    assert api.api_shap_summary()
    assert api.api_backtest_summary()["static_revenue"] > 0
    validation = api.api_validation_summary()
    assert validation["retail_metrics"] and validation["instacart_metrics"]
    assert api.api_project_metrics()["forecast_mae"] > 0


def test_adjustment_layer():
    assert load_model() is not None
    request = PricingRequest(
        base_price=100, inventory=10_000, forecast=90, day_of_week=1, remaining_steps=30
    )
    result = api.api_predict_price(request)
    assert result.adjusted_multiplier == min(1.6, round(result.raw_multiplier + 0.2, 2))
    assert result.recommended_price == request.base_price * result.adjusted_multiplier
