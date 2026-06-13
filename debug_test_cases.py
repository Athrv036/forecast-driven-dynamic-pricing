import numpy as np

test_cases = [
    {"label": "Test 1", "base_price": 100, "forecast": 4000, "inventory": 2000,  "day": 4},
    {"label": "Test 2", "base_price": 100, "forecast": 200,  "inventory": 45000, "day": 0},
    {"label": "Test 3", "base_price": 100, "forecast": 1500, "inventory": 25000, "day": 5},
    {"label": "Test 4", "base_price": 100, "forecast": 5000, "inventory": 500,   "day": 6},
    {"label": "Test 5", "base_price": 100, "forecast": 10,   "inventory": 50000, "day": 2},
]

elasticity = 1.5
holding_cost_rate = 0.02
initial_inventory = 50000.0

for t in test_cases:
    multiplier = 1.0
    actual_price = t["base_price"] * multiplier
    expected_demand = t["forecast"] * (1 - elasticity * (multiplier - 1.0))
    units_sold = max(0, int(np.round(expected_demand)))
    units_sold = min(units_sold, t["inventory"])
    
    current_inventory = t["inventory"] - units_sold
    
    revenue = units_sold * actual_price
    holding_cost = current_inventory * holding_cost_rate
    stockout_penalty = 1000 if current_inventory <= 0 else 0
    inventory_ratio = float(t["inventory"]) / initial_inventory
    
    price_penalty = 0
    if inventory_ratio > 0.75 and multiplier > 1.2:
        price_penalty += 200
    if inventory_ratio < 0.25 and multiplier < 1.0:
        price_penalty += 200
        
    print(f"--- {t['label']} ---")
    print(f"inventory_ratio: {inventory_ratio:.3f}")
    print(f"multiplier: {multiplier}")
    print(f"reward components:")
    print(f"  - revenue: {revenue}")
    print(f"  - holding_cost: {holding_cost}")
    print(f"  - stockout_penalty: {stockout_penalty}")
    print(f"  - price_penalty: {price_penalty}")
    print(f"  - total_reward: {revenue - holding_cost - stockout_penalty - price_penalty}\n")
