"""
test_actual_diversity.py
========================
Runs the trained DQN agent through random synthetic states and records the
frequency of each action chosen. This describes the saved policy on synthetic inputs.
"""

from src.paths import ROOT
import numpy as np
from src.rl.retail_env import HORIZON, MAX_FORECAST, MULTIPLIERS, observation
from stable_baselines3 import DQN

ACTION_MULTIPLIERS = MULTIPLIERS


def sample_states(n=500):
    """Seeded pre/post comparison with a 25% forecast boost on promotion days."""
    rng = np.random.default_rng(42)
    prices = rng.uniform(50, 200, n)
    promo = rng.integers(0, 2, n)
    demand = np.minimum(MAX_FORECAST, rng.uniform(5, 125, n) * (1 + 0.25 * promo))
    stocks = rng.integers(100, 100001, n)
    days = rng.integers(0, 7, n)
    steps = rng.integers(1, HORIZON + 1, n)
    return np.stack([observation(*row) for row in zip(prices, demand, stocks, days, steps)])


def test_market_coverage():
    model = DQN.load(ROOT / "models/dqn_agent.zip")
    actions, _ = model.predict(sample_states(), deterministic=True)
    counts = np.bincount(actions, minlength=len(MULTIPLIERS))
    print("Seeded 500-state action counts", counts)
    assert counts.sum() == 500
    assert np.count_nonzero(counts) >= 3
    assert counts.max() < 400


def main():
    print("Loading environment and model...")

    model = DQN.load(ROOT / "models/dqn_agent.zip")

    print("\nRunning 1000 random states through DQN to check for diversity...")
    action_counts = {i: 0 for i in range(len(ACTION_MULTIPLIERS))}

    rng = np.random.RandomState(42)
    for _ in range(1000):
        p = rng.uniform(50, 200)
        f = rng.uniform(0, MAX_FORECAST)
        i = rng.uniform(0, 100000)
        d = rng.randint(0, 7)
        r = rng.randint(1, HORIZON + 1)

        obs = observation(p, f, i, d, r)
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
    assert sum(count > 0 for count in counts.values()) >= 3


if __name__ == "__main__":
    main()
