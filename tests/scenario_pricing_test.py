from src.paths import ROOT

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN


ACTION_MULTIPLIERS = np.array([0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6], dtype=np.float32)
BASE_PRICE = 100.0


def describe_behavior(multiplier, inventory, forecast, remaining_steps):
    if multiplier >= 1.4:
        return "Aggressive premium pricing to protect limited supply."
    if multiplier >= 1.2:
        return "Moderate markup to capture value from stronger demand."
    if multiplier >= 1.0:
        return "Balanced pricing with limited urgency to clear stock."
    if inventory >= 0.7 and remaining_steps <= 0.2:
        return "Clearance-oriented pricing to reduce leftover stock."
    if inventory >= 0.7 and forecast <= 0.3:
        return "Discounting to move excess inventory during weak demand."
    if inventory <= 0.2 and forecast >= 0.7:
        return "Conservative discount despite scarcity conditions."
    return "Mild discounting to keep sell-through moving."


def main(output_path=ROOT / "reports/figures/scenario_pricing_behavior.png"):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = DQN.load(ROOT / "models/dqn_agent.zip")

    scenarios = [
        ("High Demand Spike", {"inventory": 0.3, "forecast": 0.9, "remaining_steps": 0.2}),
        ("Overstock Situation", {"inventory": 0.9, "forecast": 0.2, "remaining_steps": 0.8}),
        ("Mid Inventory Normal Demand", {"inventory": 0.5, "forecast": 0.5, "remaining_steps": 0.5}),
        ("End-of-Season Clearance", {"inventory": 0.7, "forecast": 0.3, "remaining_steps": 0.1}),
        ("Low Inventory Scarcity", {"inventory": 0.1, "forecast": 0.8, "remaining_steps": 0.6}),
    ]

    print("\n" + "=" * 72)
    print("  SCENARIO PRICING TEST")
    print("=" * 72)

    names = []
    chosen_multipliers = []

    for name, values in scenarios:
        observation = np.array([[
            BASE_PRICE / 200.0,
            values["forecast"],
            values["inventory"],
            0.5,
            values["remaining_steps"],
        ]], dtype=np.float32)

        action, _ = model.predict(observation, deterministic=True)
        action_idx = int(np.asarray(action).item())
        multiplier = float(ACTION_MULTIPLIERS[action_idx])
        price = BASE_PRICE * multiplier
        interpretation = describe_behavior(
            multiplier,
            values["inventory"],
            values["forecast"],
            values["remaining_steps"],
        )

        names.append(name)
        chosen_multipliers.append(multiplier)

        print(f"\n{name}")
        print(f"  Observation: {observation[0].round(3).tolist()}")
        print(f"  Action idx : {action_idx}")
        print(f"  Multiplier : {multiplier:.1f}x")
        print(f"  Price      : ${price:.2f}")
        print(f"  Interpretation: {interpretation}")

    print("\n" + "=" * 72)

    plt.figure(figsize=(11, 6))
    bars = plt.bar(names, chosen_multipliers, color=["#1f4e79", "#2e8b57", "#8c564b", "#d2691e", "#7f3c8d"])
    plt.axhline(1.0, color="#444444", linestyle="--", linewidth=1)
    plt.ylim(0.75, 1.65)
    plt.ylabel("Chosen Price Multiplier")
    plt.title("Scenario Pricing Behavior")
    plt.xticks(rotation=15, ha="right")

    for bar, multiplier in zip(bars, chosen_multipliers):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{multiplier:.1f}x",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved figure to {output_path}")
    plt.close()
    return chosen_multipliers


def test_scenario_report(tmp_path):
    path = tmp_path / "scenarios.png"
    choices = main(path)
    assert len(choices) == 5
    assert all(price in ACTION_MULTIPLIERS for price in choices)
    assert path.read_bytes().startswith(b"\x89PNG")


if __name__ == "__main__":
    main()
