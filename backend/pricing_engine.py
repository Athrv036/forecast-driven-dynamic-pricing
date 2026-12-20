import numpy as np
if __package__:
    from .schemas import PricingRequest, PricingResponse
    from .model_loader import load_model
else:  # Support uvicorn api:app --app-dir backend
    from schemas import PricingRequest, PricingResponse
    from model_loader import load_model

# Constants for normalization (matching retail_env.py)
MAX_PRICE = 200.0
MAX_INVENTORY = 100000.0
MAX_DAY = 6.0
MAX_STEPS = 60.0
MAX_FORECAST = 100.0  # approximate

MULTIPLIERS = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]

def predict_price(request: PricingRequest) -> PricingResponse:
    model = load_model()
    
    # 1. Normalize State
    norm_price = request.base_price / MAX_PRICE
    norm_forecast = request.forecast / MAX_FORECAST
    norm_inv = request.inventory / MAX_INVENTORY
    norm_day = request.day_of_week / MAX_DAY
    norm_steps = request.remaining_steps / MAX_STEPS
    
    state = np.array([[
        norm_price,
        norm_forecast,
        norm_inv,
        norm_day,
        norm_steps
    ]], dtype=np.float32)
    
    # 2. Call Model
    action_idx = 4 # default to index 4 (1.0x) if model fails
    if model is not None:
        try:
            action, _ = model.predict(state, deterministic=True)
            action_idx = int(action[0]) if isinstance(action, (np.ndarray, list)) else int(action)
        except Exception as e:
            print(f"Error during prediction: {e}")
            
    raw_multiplier = MULTIPLIERS[action_idx]
    
    # 3. Apply adjustment layer
    adjusted_multiplier = raw_multiplier
    
    if norm_inv > 0.8:
        adjusted_multiplier -= 0.1
    elif norm_inv < 0.2:
        adjusted_multiplier += 0.1
        
    if norm_forecast > 0.7:
        adjusted_multiplier += 0.1
    elif norm_forecast < 0.3:
        adjusted_multiplier -= 0.1
        
    # Clamp
    adjusted_multiplier = round(max(0.8, min(1.6, adjusted_multiplier)), 2)
    
    # 4. Return
    recommended_price = request.base_price * adjusted_multiplier
    
    # Determine Strategy Label
    if adjusted_multiplier > 1.0:
        strategy_label = "Scarcity Pricing (High Demand/Low Inv)"
    elif adjusted_multiplier < 1.0:
        strategy_label = "Clearance Pricing (Low Demand/High Inv)"
    else:
        strategy_label = "Neutral / Stable Pricing"
        
    return PricingResponse(
        raw_multiplier=float(raw_multiplier),
        adjusted_multiplier=float(adjusted_multiplier),
        recommended_price=float(recommended_price),
        strategy_label=strategy_label
    )
