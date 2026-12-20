from src.paths import ROOT
import os
import time
import math
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from src.rl.retail_env import RetailPricingEnv

"""
Why more timesteps improve learning:
RL agents learn through trial and error. With only 20,000 timesteps, the agent might only experience 
a few full episodes (if an episode spans many days). Increasing to 100,000 timesteps allows the agent 
to explore the state space more thoroughly, reducing variance and leading to a more stable and optimal 
pricing policy.

Why forecast helps pricing:
If the agent only knows the current inventory and the day of the week, it can guess seasonal patterns. 
However, explicit demand forecasts D_hat(t) give the agent direct insight into expected upcoming sales 
spikes or dips. It can proactively raise prices to capitalize on high demand or drop prices to clear 
inventory during lulls, maximizing overall revenue.

Why ablation is critical research result:
Comparing the forecast-aware agent directly against an identical agent without the forecast proves 
whether the Stage 1 forecasting pipeline provides actual economic value. If the forecast agent achieves 
a positive Revenue Lift, it validates the core hypothesis of the project.
"""

class CustomLoggingCallback(BaseCallback):
    """
    Custom callback for logging episode rewards and handling early stopping 
    if rewards become NaN or infinite (Step 9).
    """
    def __init__(self, verbose=0):
        super(CustomLoggingCallback, self).__init__(verbose)
        self.episode_count = 0
        self.episode_rewards = []
        self.current_reward = 0.0

    def _on_step(self) -> bool:
        # Extract reward from the environment step
        reward = self.locals.get("rewards", [0])[0]
        
        # Step 9: Early Stop Safety
        if math.isnan(reward) or math.isinf(reward):
            print("\nWARNING: Invalid reward (NaN or Inf) detected. Stopping training safely.")
            return False
            
        self.current_reward += reward
        
        # Check if episode is done
        dones = self.locals.get("dones", [False])
        if dones[0]:
            self.episode_count += 1
            self.episode_rewards.append(self.current_reward)
            
            # Step 4: Periodic Logging
            if self.episode_count % 10 == 0 or self.episode_count == 1:
                avg_reward = np.mean(self.episode_rewards[-10:])
                print(f"  Episode {self.episode_count:4d} | Total Reward: {self.current_reward:10.2f} | Avg Reward (last 10): {avg_reward:10.2f}")
                
            self.current_reward = 0.0
            
        return True


def evaluate_agent(env, model, num_episodes=1):
    """Evaluates an agent on the environment and returns cumulative rewards and step timeline."""
    all_rewards = []
    for _ in range(num_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        rewards_over_time = []
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            rewards_over_time.append(reward)
            done = terminated or truncated
        all_rewards.append(rewards_over_time)
    
    return np.mean(all_rewards, axis=0), np.sum(all_rewards) / num_episodes


def main():
    # Step 3: Add Random Seed for Reproducibility
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print(f"Set random seed for reproducibility: {SEED}")
    
    # Create directories
    os.makedirs(ROOT / "models", exist_ok=True)
    os.makedirs(ROOT / "reports/figures", exist_ok=True)
    os.makedirs(ROOT / "data/processed", exist_ok=True)
    os.makedirs(ROOT / "logs", exist_ok=True)
    
    print("\nInitializing Environments with 50,000 inventory (realistic stock pressure)...")
    env_with_forecast = RetailPricingEnv(include_forecast=True,  initial_inventory=50000)
    env_no_forecast   = RetailPricingEnv(include_forecast=False, initial_inventory=50000)
    print(f"Forecast env observation shape: {env_with_forecast.observation_space.shape}")
    print(f"No-forecast env observation shape: {env_no_forecast.observation_space.shape}")
    
    # Step 1: Increase Training Timesteps
    TOTAL_TIMESTEPS = 80000
    print(f"Total Training Timesteps per agent: {TOTAL_TIMESTEPS}")
    
    # Hyperparameters tuned to reduce policy collapse:
    # - exploration_fraction=0.9 keeps epsilon-greedy exploration active for most of training
    # - exploration_final_eps=0.50 preserves much more action diversity late in learning
    # - a deeper network gives the Q-function more capacity to separate time-aware states
    # - a longer warmup and larger replay buffer reduce early lock-in to one action
    dqn_hyperparams = {
        "learning_rate": 0.0005,
        "gamma": 0.95,
        "batch_size": 32,
        "buffer_size": 150000,
        "train_freq": 4,
        "target_update_interval": 500,
        "learning_starts": 5000,
        "exploration_fraction": 0.9,
        "exploration_initial_eps": 1.0,
        "exploration_final_eps": 0.50,
        "policy_kwargs": {"net_arch": [256, 256, 128]},
    }

    # --------------------------------------------------
    # Agent A: DQN WITH Forecast
    # --------------------------------------------------
    print("\n--- Training Agent A: DQN with Forecast ---")
    start_time = time.time()
    dqn_model = DQN("MlpPolicy", env_with_forecast, **dqn_hyperparams,
                    tensorboard_log=str(ROOT / "logs"), verbose=0, seed=SEED)
    dqn_model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=CustomLoggingCallback())
    dqn_model.save(ROOT / "models/dqn_agent.zip")
    print(f"DQN (Forecast) Training Time: {time.time() - start_time:.2f}s")
    
    # --------------------------------------------------
    # Agent B: PPO WITH Forecast — SKIP RETRAINING, load existing
    # --------------------------------------------------
    print("\n--- Agent B: PPO — Loading existing model (not retrained this run) ---")
    from stable_baselines3 import PPO
    ppo_model = None
    try:
        ppo_model = PPO.load(ROOT / "models/ppo_agent.zip", env=env_with_forecast)
        print("PPO model loaded from models/ppo_agent.zip")
    except ValueError as exc:
        print(f"Skipping PPO evaluation because the saved model is incompatible with the new observation space: {exc}")
    
    # --------------------------------------------------
    # Agent C: DQN WITHOUT Forecast (Ablation Study)
    # --------------------------------------------------
    print("\n--- Training Agent C: DQN without Forecast (Ablation) ---")
    start_time = time.time()
    dqn_ablation_model = DQN("MlpPolicy", env_no_forecast, **dqn_hyperparams,
                             tensorboard_log=str(ROOT / "logs"), verbose=0, seed=SEED)
    dqn_ablation_model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=CustomLoggingCallback())
    dqn_ablation_model.save(ROOT / "models/dqn_ablation.zip")
    print(f"DQN (No Forecast) Training Time: {time.time() - start_time:.2f}s")
    
    
    # --------------------------------------------------
    # Evaluation
    # --------------------------------------------------
    print("\n--- Evaluating Models (1 Episode, Deterministic) ---")
    dqn_rewards_time, dqn_total_reward = evaluate_agent(env_with_forecast, dqn_model)
    if ppo_model is not None:
        ppo_rewards_time, ppo_total_reward = evaluate_agent(env_with_forecast, ppo_model)
    else:
        ppo_rewards_time, ppo_total_reward = None, np.nan
    dqn_abl_rewards_time, dqn_abl_total_reward = evaluate_agent(env_no_forecast, dqn_ablation_model)
    
    # Compute Revenue Lift
    if dqn_abl_total_reward > 0:
        lift = ((dqn_total_reward - dqn_abl_total_reward) / dqn_abl_total_reward) * 100
    elif dqn_abl_total_reward < 0 and dqn_total_reward > dqn_abl_total_reward:
        lift = float('inf')
    else:
        lift = 0.0

    # Save Results to CSV
    results_rows = [
        {"Model": "DQN_with_Forecast", "Total_Reward": dqn_total_reward},
        {"Model": "DQN_without_Forecast", "Total_Reward": dqn_abl_total_reward},
    ]
    if ppo_model is not None:
        results_rows.insert(1, {"Model": "PPO_with_Forecast", "Total_Reward": ppo_total_reward})
    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(ROOT / "data/processed/rl_comparison_results.csv", index=False)
    
    # --------------------------------------------------
    # Step 7: Generate Updated Reward Plot
    # --------------------------------------------------
    plt.figure(figsize=(10, 6))
    
    dqn_cumsum = np.cumsum(dqn_rewards_time)
    dqn_abl_cumsum = np.cumsum(dqn_abl_rewards_time)
    
    plt.plot(dqn_cumsum,     label='DQN (with Forecast)',     color='#2c3e50', linewidth=2)
    if ppo_rewards_time is not None:
        ppo_cumsum = np.cumsum(ppo_rewards_time)
        plt.plot(ppo_cumsum, label='PPO (with Forecast)', color='#27ae60', linewidth=2)
    plt.plot(dqn_abl_cumsum, label='DQN (without Forecast)',  color='#c0392b', linewidth=2, linestyle='--')
    
    plt.title('Cumulative Revenue Over Evaluation Episode', fontsize=14, fontweight='bold')
    plt.xlabel('Evaluation Timestep (Days)', fontsize=12)
    plt.ylabel('Cumulative Revenue ($)', fontsize=12)
    plt.legend(fontsize=12, framealpha=0.9)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plot_path = ROOT / "reports/figures/reward_comparison.png"
    plt.savefig(plot_path, dpi=150)
    print(f"Plot saved to {plot_path}")
    
    # --------------------------------------------------
    # Step 8: Print Final Summary
    # --------------------------------------------------
    print("\n" + "="*50)
    print("  FINAL EVALUATION SUMMARY")
    print("="*50)
    print(f"DQN Forecast:    {dqn_total_reward:12,.0f}")
    if ppo_model is not None:
        print(f"PPO Forecast:    {ppo_total_reward:12,.0f}")
    else:
        print("PPO Forecast:    skipped (checkpoint uses prior observation space)")
    print(f"DQN No Forecast: {dqn_abl_total_reward:12,.0f}")
    
    sign = "+" if lift >= 0 else ""
    print(f"Revenue Lift:    {sign}{lift:.2f}%")
    print("="*50)


if __name__ == "__main__":
    main()
