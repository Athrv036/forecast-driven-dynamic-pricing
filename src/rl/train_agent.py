"""Fit the three policies on identical seeded synthetic demand paths."""
import torch
from stable_baselines3 import DQN, PPO

from src.paths import ROOT
from src.rl.retail_env import RetailPricingEnv

STEPS = 32_768
SEED = 42


def main():
    torch.set_num_threads(1)
    (ROOT / "models").mkdir(exist_ok=True)
    for name, algorithm in [("dqn_agent", DQN), ("ppo_agent", PPO), ("dqn_ablation", DQN)]:
        env = RetailPricingEnv(training=True, include_forecast=name != "dqn_ablation")
        if algorithm is DQN:
            # Broad warmup, then decay exploration while refreshing short-horizon targets.
            params = dict(learning_rate=0.0005, batch_size=128, buffer_size=30_000,
                          learning_starts=1500, train_freq=4, target_update_interval=400,
                          exploration_fraction=0.75, exploration_final_eps=0.12)
        else:
            params = dict(learning_rate=0.001, n_steps=512, batch_size=128, n_epochs=8)
        model = algorithm("MlpPolicy", env, seed=SEED, device="cpu", gamma=0.1,
                          policy_kwargs=dict(net_arch=[64, 64]), **params)
        model.learn(total_timesteps=STEPS)
        model.save(ROOT / "models" / name)
        print(f"Saved {name} after {model.num_timesteps} steps", flush=True)
        env.close()


if __name__ == "__main__":
    main()
