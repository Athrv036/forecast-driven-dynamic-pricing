"""
test_actual_diversity.py
========================
Runs the trained DQN agent through random synthetic states and records the
frequency of each action chosen. This describes the saved policy on synthetic inputs.
"""

from src.paths import ROOT
import numpy as np
import pandas as pd
from stable_baselines3 import DQN

ACTION_MULTIPLIERS = np.array([0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])
MAX_INVENTORY = 100_000
MAX_FORECAST = 5_200.0
MAX_EPISODE_LENGTH = max(len(pd.read_csv(ROOT / "data/processed/ensemble_forecast.csv")), 1)


def make_obs(base_price, forecast, inventory, day_idx, remaining_steps):
    return np.array([[
        base_price / 200.0,
        forecast / MAX_FORECAST,
        inventory / MAX_INVENTORY,
        day_idx / 6.0,
        remaining_steps / MAX_EPISODE_LENGTH,
    ]], dtype=np.float32)


def main():
    print("Loading environment and model...")

    model = DQN.load(ROOT / "models/dqn_agent.zip")

    print("\nRunning 1000 random states through DQN to check for diversity...")
    action_counts = {i: 0 for i in range(len(ACTION_MULTIPLIERS))}

    rng = np.random.RandomState(42)
    for _ in range(1000):
        p = rng.uniform(50, 200)
        f = rng.uniform(0, 5200)
        i = rng.uniform(0, 100000)
        d = rng.randint(0, 7)
        r = rng.randint(0, MAX_EPISODE_LENGTH + 1)

        obs = make_obs(p, f, i, d, r)
        action, _ = model.predict(obs, deterministic=True)
        action = int(np.asarray(action).item())
        assert 0 <= action < len(ACTION_MULTIPLIERS)
        action_counts[action] += 1

    print("\n" + "=" * 50)
    print("  ACTION FREQUENCY OVER 1000 RANDOM STATES")
    print("=" * 50)

    unique_actions = 0
    for action, count in action_counts.items():
        if count > 0:
            unique_actions += 1
            mult = ACTION_MULTIPLIERS[action]
            print(f"  Action {action} ({mult:.1f}x) chosen {count} times")

    print("-" * 50)
    print(f"  Total Unique Actions: {unique_actions} / {len(ACTION_MULTIPLIERS)}")
    print("=" * 50)
    return action_counts


def test_action_frequency():
    counts = main()
    assert sum(counts.values()) == 1000
    assert max(counts.values()) > 0


if __name__ == "__main__":
    main()
