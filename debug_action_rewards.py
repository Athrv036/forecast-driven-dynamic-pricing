from retail_env import RetailPricingEnv
import numpy as np


def main():
    env = RetailPricingEnv()

    test_states = [
        ("Low inventory, high demand", [0.5, 0.8, 0.1, 0.8, 0.9]),
        ("High inventory, low demand", [0.5, 0.1, 0.9, 0.2, 0.9]),
        ("Medium inventory, medium demand", [0.5, 0.5, 0.5, 0.5, 0.5]),
        ("Very low inventory, high demand", [0.5, 0.9, 0.05, 1.0, 0.2]),
        ("Very high inventory, low demand", [0.5, 0.05, 1.0, 0.3, 0.2]),
    ]

    multipliers = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]

    print("\n" + "=" * 72)
    print("  DEBUG ACTION REWARDS")
    print("=" * 72)

    for name, state in test_states:
        state = np.asarray(state, dtype=np.float32)
        print(f"\n----- {name}")
        print(f"State: {state.round(4).tolist()}")

        rewards = []
        for action_idx in range(9):
            reward = env.simulate_reward(state, action_idx)
            rewards.append(reward)
            print(
                f"Action {action_idx} | "
                f"Multiplier {multipliers[action_idx]:.1f} | "
                f"Reward: {reward:,.2f}"
            )

        best_action = int(np.argmax(rewards))
        best_reward = rewards[best_action]
        print(
            f"BEST ACTION -> {best_action} | "
            f"Multiplier {multipliers[best_action]:.1f} | "
            f"Reward: {best_reward:,.2f}"
        )

    print("\n" + "=" * 72)


if __name__ == "__main__":
    main()
