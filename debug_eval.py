import numpy as np
from retail_env import RetailPricingEnv

env = RetailPricingEnv()
env.reset()

print("Debug Log for Actions with High Inventory")
env.current_inventory = 90000
env.initial_inventory = 100000
env.current_step = 0
env.forecast_data[0] = 4000

for action in range(9):
    obs = env._get_observation()
    
    # Manually calculate what step would do without changing state
    multiplier = env.action_multipliers[action]
    actual_price = env.base_price * multiplier
    expected_demand = 4000 * (1 - env.elasticity * (multiplier - 1.0))
    units_sold = max(0, int(np.round(expected_demand)))
    units_sold = min(units_sold, env.current_inventory)
    
    revenue = units_sold * actual_price
    holding_cost = env.current_inventory * env.holding_cost_rate
    stockout_penalty = 1000 if env.current_inventory <= 0 else 0
    inventory_ratio = env.current_inventory / env.initial_inventory
    
    price_penalty = 0
    if inventory_ratio > 0.75 and multiplier > 1.2:
        price_penalty += 200
    if inventory_ratio < 0.25 and multiplier < 1.0:
        price_penalty += 200
        
    reward = revenue - holding_cost - stockout_penalty - price_penalty
    
    print(f"Multiplier: {multiplier:.1f} | Inv Ratio: {inventory_ratio:.2f} | Rev: {revenue:8.1f} | Hold Cost: {holding_cost:6.1f} | Penalty: {price_penalty:3.1f} | Reward: {reward:8.1f}")
