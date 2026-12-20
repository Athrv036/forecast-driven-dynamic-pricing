from src.paths import ROOT
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import os

class RetailPricingEnv(gym.Env):
    """
    Custom Gymnasium environment for Retail Pricing based on demand forecasts.
    
    Why Store 1 is used:
    We focus on Store 1 to keep the environment simple, fast, and easy to debug 
    during initial development and testing of the reinforcement learning agent.
    This prevents the state space from becoming overly complex initially.
    
    Why D_hat(t) is part of the state:
    The predicted demand D_hat(t) (from our ensemble forecasting model) provides the 
    agent with crucial forward-looking context about expected customer behavior. 
    This allows the agent to adjust prices proactively based on anticipated demand 
    rather than just reacting to past data.
    
    How the reward function works:
    The primary goal is to maximize cumulative revenue, calculated as units_sold * actual_price 
    at each timestep. If the inventory reaches zero, a stockout_penalty is subtracted 
    from the reward, incentivizing the agent to manage inventory carefully, pace 
    its sales, and avoid running out of stock prematurely.
    
    How the action space is discrete:
    We use a Discrete(9) action space, corresponding to 9 distinct price multipliers 
    ranging from 0.8 to 1.6 (e.g., 0.8x base price, 1.2x base price). Discrete actions 
    are often easier and faster for standard RL algorithms (like DQN or standard PPO) 
    to learn compared to continuous action spaces, while still providing enough 
    granularity for effective pricing strategies.
    """

    def __init__(self, data_path=ROOT / "data/processed/ensemble_forecast.csv",
                 base_price=100, initial_inventory=50000, 
                 elasticity=1.5, stockout_penalty=1000, holding_cost_rate=0.02,
                 include_forecast=True, episode_length=60):
        super(RetailPricingEnv, self).__init__()
        
        self.data_path = data_path
        self.base_price = base_price
        self.initial_inventory = initial_inventory
        self.elasticity = elasticity
        self.stockout_penalty = stockout_penalty
        self.holding_cost_rate = holding_cost_rate
        self.include_forecast = include_forecast
        
        # Load and prepare data
        self._load_data()
        
        # Define Action Space: 9 discrete multipliers [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]
        self.action_multipliers = np.array([0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])
        self.action_space = spaces.Discrete(len(self.action_multipliers))
        
        # Define Observation Space (Normalized)
        if self.include_forecast:
            # [normalized_price, normalized_forecast, normalized_inventory,
            #  normalized_day, normalized_remaining_steps]
            low = np.zeros(5, dtype=np.float32)
            high = np.ones(5, dtype=np.float32)
            self.observation_space = spaces.Box(low=low, high=high, shape=(5,), dtype=np.float32)
        else:
            # [normalized_price, normalized_inventory,
            #  normalized_day, normalized_remaining_steps]
            low = np.zeros(4, dtype=np.float32)
            high = np.ones(4, dtype=np.float32)
            self.observation_space = spaces.Box(low=low, high=high, shape=(4,), dtype=np.float32)
        
        self.episode_length = min(int(episode_length), self.max_steps)
        self.start_index = 0
        self.current_step = 0
        self.current_inventory = self.initial_inventory

    def _load_data(self):
        """Helper method to load forecast data."""
        if os.path.exists(self.data_path):
            df = pd.read_csv(self.data_path)
            
            # Use Store 1 only
            if 'Store' in df.columns:
                df = df[df['Store'] == 1].copy()
                
            # Sort by date if available
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'])
                df = df.sort_values('Date')
                
            # Identify the forecast column (D_hat)
            # Assuming 'Ensemble_Forecast' based on previous stages, or fallback to variations
            forecast_cols = ['Ensemble_Forecast', 'Forecast', 'Predicted_Sales', 'Sales', 'best_ensemble']
            forecast_col = next((col for col in forecast_cols if col in df.columns), None)
            
            if forecast_col:
                raw_forecast = df[forecast_col].values
            else:
                # Fallback to the last numerical column if names don't match
                num_cols = df.select_dtypes(include=[np.number]).columns
                raw_forecast = df[num_cols[-1]].values if len(num_cols) > 0 else np.random.randint(20, 80, size=100)
                
            # Apply 7-day rolling average smoothing to reduce noise
            forecast_series = pd.Series(raw_forecast)
            forecast_smoothed = forecast_series.rolling(window=7, min_periods=1).mean()
            # Fill missing values (ffill for forward fill, bfill for start)
            forecast_smoothed = forecast_smoothed.ffill().bfill().values
            # Prevent negative demand
            self.forecast_data = np.maximum(forecast_smoothed, 0)
                
            # Extract day of week
            if 'date' in df.columns:
                self.day_of_week_data = pd.to_datetime(df['date']).dt.dayofweek.values
            elif 'Date' in df.columns:
                self.day_of_week_data = df['Date'].dt.dayofweek.values
            elif 'DayOfWeek' in df.columns:
                # Assuming 1-7 in data, mapping to 0-6
                self.day_of_week_data = df['DayOfWeek'].values - 1 
            else:
                self.day_of_week_data = np.zeros(len(self.forecast_data))
                
        else:
            print(f"Warning: File not found at {self.data_path}. Using dummy data.")
            self.forecast_data = np.random.randint(20, 80, size=100)
            self.day_of_week_data = np.random.randint(0, 7, size=100)
            
        self.max_steps = len(self.forecast_data)
        
        # Max forecast value for normalization
        self.max_forecast_value = np.max(self.forecast_data) if len(self.forecast_data) > 0 else 1.0
        if self.max_forecast_value <= 0:
            self.max_forecast_value = 1.0

    def reset(self, seed=None, options=None):
        """Resets the environment to the initial state."""
        super().reset(seed=seed)
        
        # Randomize initial inventory while keeping time-left explicit in state.
        self.initial_inventory = np.random.randint(10000, 100000)
        self.current_inventory = self.initial_inventory
        max_start = max(len(self.forecast_data) - self.episode_length, 1)
        self.start_index = np.random.randint(0, max_start)
        self.current_step = 0
        
        obs = self._get_observation()
        info = {}
        
        return obs, info

    def _get_observation(self):
        """Constructs the normalized state vector S_t."""
        data_index = min(self.start_index + self.current_step, self.max_steps - 1)
        if self.current_step < self.episode_length:
            predicted_demand = self.forecast_data[data_index]
            day_of_week = self.day_of_week_data[data_index]
        else:
            predicted_demand = 0.0
            day_of_week = 0.0
            
        normalized_price = self.base_price / 200.0
        normalized_forecast = predicted_demand / self.max_forecast_value
        
        # Max realistic inventory is 100k due to the random reset.
        normalized_inventory = max(0.0, self.current_inventory / 100000.0)
        normalized_day = day_of_week / 6.0
        remaining_steps = max(self.episode_length - self.current_step, 0)
        normalized_remaining_steps = remaining_steps / max(self.episode_length, 1)
        assert 0.0 <= normalized_remaining_steps <= 1.0
            
        if self.include_forecast:
            obs = np.array([
                normalized_price,
                normalized_forecast,
                normalized_inventory,
                normalized_day,
                normalized_remaining_steps
            ], dtype=np.float32)
        else:
            obs = np.array([
                normalized_price,
                normalized_inventory,
                normalized_day,
                normalized_remaining_steps
            ], dtype=np.float32)
        
        return obs

    def _evaluate_action(self, inventory_before_sale, forecast, remaining_steps_before_action, action_idx):
        """Evaluates one action under the current reward function without mutating state."""
        inventory_before_sale = float(np.clip(inventory_before_sale, 0.0, 100000.0))
        forecast = float(max(forecast, 0.0))
        remaining_steps_before_action = max(int(remaining_steps_before_action), 1)

        inventory_ratio = np.clip(inventory_before_sale / 100000.0, 0.0, 1.0)
        remaining_steps_ratio = remaining_steps_before_action / max(self.episode_length, 1)

        multiplier = float(self.action_multipliers[action_idx])
        actual_price = self.base_price * multiplier

        expected_demand = forecast * (1 - self.elasticity * (multiplier - 1.0))
        units_sold = max(0, int(np.round(expected_demand)))
        units_sold = min(units_sold, int(np.round(inventory_before_sale)))

        inventory_after_sale = max(inventory_before_sale - units_sold, 0.0)
        revenue = units_sold * actual_price
        holding_cost = inventory_after_sale * self.holding_cost_rate
        stockout_penalty = self.stockout_penalty if inventory_after_sale <= 0 else 0.0

        scarcity_target = 0.8 + (1 - inventory_ratio) * 0.8
        clearance_shift = inventory_ratio * (1 - remaining_steps_ratio) * 0.6
        target_multiplier = float(np.clip(scarcity_target - clearance_shift, 0.8, 1.6))
        multiplier_deviation = abs(multiplier - target_multiplier)
        price_penalty = multiplier_deviation * 900

        required_sell_through = inventory_before_sale / remaining_steps_before_action
        pace_gap = max(required_sell_through - units_sold, 0.0)
        pace_penalty = pace_gap * 60

        reward = revenue - holding_cost - stockout_penalty - price_penalty - pace_penalty

        done = bool(remaining_steps_before_action <= 1 or inventory_after_sale <= 0)
        leftover_penalty = 0.0
        if done:
            leftover_penalty = float(inventory_after_sale * 1)
            reward -= leftover_penalty

        return {
            "reward": float(reward),
            "multiplier": multiplier,
            "actual_price": float(actual_price),
            "forecasted_demand": forecast,
            "units_sold": int(units_sold),
            "revenue": float(revenue),
            "inventory_remaining": float(inventory_after_sale),
            "remaining_steps": max(remaining_steps_before_action - 1, 0),
            "leftover_penalty": float(leftover_penalty),
            "target_multiplier": target_multiplier,
            "pace_penalty": float(pace_penalty),
        }

    def simulate_reward(self, state, action_idx):
        """
        Scores an action for a normalized representative state without mutating the env.

        Expected state format when include_forecast=True:
        [normalized_price, normalized_forecast, normalized_inventory, normalized_day, normalized_remaining_steps]
        """
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        if self.include_forecast and state.size != 5:
            raise ValueError("simulate_reward expects a 5-feature normalized state when include_forecast=True")
        if not self.include_forecast and state.size != 4:
            raise ValueError("simulate_reward expects a 4-feature normalized state when include_forecast=False")

        inventory_before_sale = float(np.clip(state[2] if self.include_forecast else state[1], 0.0, 1.0) * 100000.0)
        forecast = float(np.clip(state[1], 0.0, 1.0) * self.max_forecast_value) if self.include_forecast else 0.0
        remaining_norm = float(np.clip(state[-1], 0.0, 1.0))
        remaining_steps_before_action = max(int(round(remaining_norm * self.episode_length)), 1)

        result = self._evaluate_action(
            inventory_before_sale=inventory_before_sale,
            forecast=forecast,
            remaining_steps_before_action=remaining_steps_before_action,
            action_idx=int(action_idx),
        )
        return result["reward"]

    def step(self, action):
        """Advances the environment by one timestep."""
        remaining_steps_before_action = max(self.episode_length - self.current_step, 1)
        data_index = min(self.start_index + self.current_step, self.max_steps - 1)
        forecast = float(self.forecast_data[data_index])
        step_result = self._evaluate_action(
            inventory_before_sale=self.current_inventory,
            forecast=forecast,
            remaining_steps_before_action=remaining_steps_before_action,
            action_idx=int(action),
        )
        self.current_inventory = step_result["inventory_remaining"]
            
        # Advance timestep
        self.current_step += 1
        
        remaining_steps = self.episode_length - self.current_step

        # Check termination conditions
        terminated = bool(self.current_step >= self.episode_length or self.current_inventory <= 0)
        truncated = False 
        done = terminated or truncated
        
        obs = self._get_observation()
        
        info = dict(step_result)
        info["inventory_remaining"] = self.current_inventory
        info["remaining_steps"] = max(remaining_steps, 0)
        
        return obs, float(step_result["reward"]), terminated, truncated, info

if __name__ == "__main__":
    print("Testing RetailPricingEnv...")
    
    # Instantiate the environment
    env = RetailPricingEnv()
    
    # Reset environment
    obs, info = env.reset()
    print(f"Observation Space: {env.observation_space}")
    print(f"Action Space: {env.action_space}")
    print(f"Initial Observation: {obs}")
    
    total_reward = 0
    terminated = False
    truncated = False
    steps = 0
    
    # Step through random actions
    print("\nRunning 5 random steps...")
    while not (terminated or truncated) and steps < 5:
        # Sample random action
        action = env.action_space.sample()
        
        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        
        print(f"\nStep {steps}:")
        print(f"  Action Index: {action} (Multiplier: {info['multiplier']})")
        print(f"  Actual Price: {info['actual_price']:.2f}")
        print(f"  Predicted Demand: {info['forecasted_demand']:.2f}")
        print(f"  Units Sold: {info['units_sold']}")
        print(f"  Inventory Remaining: {info['inventory_remaining']}")
        print(f"  Reward: {reward:.2f}")
        print(f"  Next Observation: {obs}")
        
    print(f"\nTest finished. Total Reward over {steps} steps: {total_reward:.2f}")
