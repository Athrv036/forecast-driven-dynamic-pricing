"""Weekly replenishment with a five-feature, price-taking demand simulator."""

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from src.paths import ROOT

MULTIPLIERS = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6)
HORIZON = 60
UNITS_PER_POINT = 50
MAX_FORECAST = 150
MAX_INVENTORY = 100_000


def observation(base_price, forecast, inventory, day_of_week, remaining_steps):
    """The dashboard and training both use a 0–150 forecast index."""
    values = [base_price / 200, forecast / MAX_FORECAST, inventory / MAX_INVENTORY,
              day_of_week / 6, remaining_steps / HORIZON]
    return np.clip(np.asarray(values, dtype=np.float32), 0, 1)


def outcome(price, forecast, inventory, day, action, realized=None):
    """Return unscaled economics. Only the simulator sees realized base demand."""
    multiplier = MULTIPLIERS[action]
    # Synthetic local elasticity declines at peaks. The floor keeps demand decreasing.
    sensitivity = max(0.55, 3.8 - 4.9 * forecast / MAX_FORECAST - 0.18 * (day >= 5))
    demand = forecast * UNITS_PER_POINT if realized is None else realized
    requested = max(0, round(demand * (1 - sensitivity * (multiplier - 1))))
    sold = min(int(inventory), requested)
    left = inventory - sold
    revenue = price * multiplier * sold
    # Cost of goods, daily carrying cost, and unmet-demand service cost.
    profit = revenue - price * (0.35 * sold + 0.0005 * left + 0.12 * (requested - sold))
    return dict(multiplier=multiplier, actual_price=price * multiplier, units_sold=sold,
                inventory_remaining=left, revenue=revenue, profit=profit,
                stockout=requested > sold, reward=profit / (price * 3000))


class RetailPricingEnv(gym.Env):
    """Train on simulated markets or replay a common sequence with observed sales."""

    def __init__(self, data_path=ROOT / "results/rl_inputs.csv",
                 base_price=100, initial_inventory=50_000, include_forecast=True,
                 episode_length=HORIZON, training=False):
        super().__init__()
        self.training = training
        self.base_price = base_price
        self.initial_inventory = initial_inventory
        self.include_forecast = include_forecast
        self.action_multipliers = np.array(MULTIPLIERS)
        self.action_space = spaces.Discrete(len(MULTIPLIERS))
        self.observation_space = spaces.Box(0, 1, shape=(5 if include_forecast else 4,),
                                            dtype=np.float32)
        if not training:
            data = pd.read_csv(data_path, parse_dates=["date"]).sort_values("date").tail(episode_length)
            self.forecast_data = np.clip(data["ridge" if "ridge" in data else "best_ensemble"].to_numpy() / UNITS_PER_POINT,
                                         0, MAX_FORECAST)
            self.realized = data.actual.to_numpy()
            self.days = data.date.dt.dayofweek.to_numpy()
            episode_length = min(episode_length, len(data))
        self.episode_length = episode_length

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.current_inventory = self.initial_inventory
        if self.training:
            rng = self.np_random
            n = self.episode_length
            self.base_price = rng.uniform(50, 200)
            self.current_inventory = int(rng.integers(1000, MAX_INVENTORY + 1))
            # Promotions are reflected in the forecast, not a separate network input.
            promo = rng.binomial(1, 0.25, n)
            self.forecast_data = np.minimum(150, rng.uniform(5, 125, n) * (1 + 0.25 * promo))
            self.realized = self.forecast_data * UNITS_PER_POINT * rng.uniform(.9, 1.1, n)
            self.days = (np.arange(n) + rng.integers(7)) % 7
        return self._get_observation(), {}

    def _get_observation(self):
        k = self.current_step
        if k >= self.episode_length:
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        state = observation(self.base_price, self.forecast_data[k], self.current_inventory,
                            self.days[k], self.episode_length - k)
        return state if self.include_forecast else np.delete(state, 1)

    def simulate_reward(self, state, action_idx):
        price, forecast, inventory, day, _ = state
        return outcome(float(price) * 200, float(forecast) * MAX_FORECAST,
                       round(inventory * MAX_INVENTORY), round(day * 6), action_idx)["reward"]

    def step(self, action):
        k = self.current_step
        info = outcome(self.base_price, self.forecast_data[k], self.current_inventory,
                       self.days[k], int(action), self.realized[k])
        self.current_inventory = info["inventory_remaining"]
        self.current_step += 1
        done = self.current_step >= self.episode_length
        # A fixed shipment every seven trading days, even after a stockout.
        if not done and self.current_step % 7 == 0:
            self.current_inventory = min(MAX_INVENTORY, self.current_inventory + 30_000)
        info["remaining_steps"] = self.episode_length - self.current_step
        return self._get_observation(), float(info["reward"]), done, False, info
