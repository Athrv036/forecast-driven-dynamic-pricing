from fastapi import HTTPException

from src.rl.retail_env import MULTIPLIERS, observation

if __package__:
    from .schemas import PricingRequest, PricingResponse
    from .model_loader import load_model
else:
    from schemas import PricingRequest, PricingResponse
    from model_loader import load_model


def predict_price(request: PricingRequest) -> PricingResponse:
    model = load_model()
    if model is None:
        raise HTTPException(status_code=503, detail="Pricing model unavailable")
    state = observation(**request.model_dump())
    action, _ = model.predict(state, deterministic=True)
    multiplier = MULTIPLIERS[int(action.item())]
    label = "Premium" if multiplier > 1 else "Discount" if multiplier < 1 else "Base price"
    return PricingResponse(
        raw_multiplier=multiplier,
        adjusted_multiplier=multiplier,  # Compatibility with the existing dashboard schema.
        recommended_price=round(request.base_price * multiplier, 2),
        strategy_label=label,
    )
