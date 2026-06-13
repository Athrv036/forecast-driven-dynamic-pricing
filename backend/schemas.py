from pydantic import BaseModel

class PricingRequest(BaseModel):
    base_price: float
    inventory: float
    forecast: float
    day_of_week: int
    remaining_steps: int

class PricingResponse(BaseModel):
    raw_multiplier: float
    adjusted_multiplier: float
    recommended_price: float
    strategy_label: str
