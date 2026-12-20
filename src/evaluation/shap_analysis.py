"""
shap_analysis.py — SHAP Explainability for the DQN Pricing Agent
=================================================================

Why SHAP?
---------
RL agents are notoriously "black boxes". A DQN agent learns a Q-value function
Q(s, a) over states and actions, but it does not expose human-readable rules.
SHAP (SHapley Additive exPlanations) is a game-theoretic framework that assigns
each input feature a "contribution score" to any given output prediction.
This allows us to answer: "Which feature — forecast, inventory, price, or day
of the week — most influenced the agent's pricing decision?"

Why RL models are hard to interpret:
-------------------------------------
Unlike supervised models where the target is fixed, RL agents optimise a dynamic
objective (maximised cumulative reward) across non-stationary episodes. The
Q-network input is the *state*, not raw data, so explainability must be applied
to the Q-network itself rather than a downstream predictor.

Why this matters for business trust:
--------------------------------------
A pricing agent that humans cannot interrogate is hard to deploy in practice.
If the SHAP values show that "predicted_demand" has the highest importance, it
confirms that Stage 1 forecasting is genuinely driving the pricing strategy,
providing strong justification for the entire two-stage architecture.
"""

from src.paths import ROOT
import os
import shap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend so it works without a display
import matplotlib.pyplot as plt
import torch
from stable_baselines3 import DQN
from src.rl.retail_env import RetailPricingEnv


# ------------------------------------------------------------------
# Utility — roll out the trained agent and collect state observations
# ------------------------------------------------------------------
def collect_states(model, env, n_episodes=3):
    """
    Run the trained agent deterministically for several episodes and
    record every state (observation) visited.  We cap at n_episodes to
    keep the SHAP computation affordable.
    """
    all_states = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            all_states.append(obs.copy())
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    return np.array(all_states, dtype=np.float32)


# ------------------------------------------------------------------
# Wrapper — expose the DQN's Q-values as a plain numpy function so
# SHAP's KernelExplainer can call it like a black-box predictor.
# ------------------------------------------------------------------
def make_q_value_fn(model):
    """
    Returns a function  f(X) -> Q-values  where X is a (N, n_features)
    numpy array and the output is (N, n_actions).

    KernelExplainer needs a callable that accepts a 2-D array and returns
    a 2-D array of predictions.  We wrap the DQN's q_net for this purpose.
    """
    policy = model.policy
    policy.set_training_mode(False)

    def q_value_fn(X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tensor = torch.as_tensor(X, dtype=torch.float32).to(policy.device)
            q_vals = policy.q_net(tensor).cpu().numpy()
        return q_vals          # shape (N, n_actions)

    return q_value_fn


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    os.makedirs(ROOT / "reports/figures", exist_ok=True)
    os.makedirs(ROOT / "reports/shap",    exist_ok=True)

    # ── 1. Load the trained forecast-aware DQN agent ──────────────
    model_path = ROOT / "models/dqn_agent.zip"
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Please run python -m src.rl.train_agent first."
        )
    print(f"Loading model from {model_path} ...")
    env = RetailPricingEnv(include_forecast=True, initial_inventory=500000)
    model = DQN.load(model_path, env=env)
    print("Model loaded successfully.")

    # Feature names matching the normalised observation vector:
    # [normalized_price, normalized_forecast, normalized_inventory,
    #  normalized_day, normalized_remaining_steps]
    feature_names = [
        "norm_base_price",
        "norm_predicted_demand",
        "norm_inventory",
        "norm_day_of_week",
        "norm_remaining_steps",
    ]

    # ── 2. Collect state observations via agent rollout ───────────
    print("\nCollecting state observations from agent rollout ...")
    all_states = collect_states(model, env, n_episodes=5)
    print(f"  Total observations collected: {len(all_states)}")

    # ── 3. Build a small representative background dataset ────────
    #
    # KernelExplainer marginalises over a *background* distribution when
    # computing Shapley values.  Using the full dataset is expensive O(N^2);
    # 50–100 samples from k-means sharding is the standard best practice.
    #
    BG_SIZE  = min(50, len(all_states))
    EXP_SIZE = min(30, len(all_states))

    np.random.seed(42)
    bg_idx   = np.random.choice(len(all_states), size=BG_SIZE,  replace=False)
    exp_idx  = np.random.choice(len(all_states), size=EXP_SIZE, replace=False)

    background  = all_states[bg_idx]
    explain_set = all_states[exp_idx]

    print(f"  Background sample size : {len(background)}")
    print(f"  Explanation sample size: {len(explain_set)}")

    # ── 4. Build the SHAP KernelExplainer ─────────────────────────
    print("\nBuilding SHAP KernelExplainer (this may take a minute) ...")
    q_fn      = make_q_value_fn(model)
    explainer = shap.KernelExplainer(q_fn, background)

    # ── 5. Compute SHAP values ─────────────────────────────────────
    #
    # shap_values is a list of arrays — one per action (9 actions for DQN).
    # We aggregate across actions by taking the mean absolute value so we get
    # a single feature-importance score regardless of which action was chosen.
    #
    print("Computing SHAP values ...")
    shap_values = explainer.shap_values(explain_set, nsamples=100, silent=True)

    # SHAP KernelExplainer with multi-output (n_actions=9) returns an ndarray.
    # The exact axis ordering differs by SHAP version.  We always know:
    #   - n_features = 5  (our observation size)
    #   - n_samples  = len(explain_set)
    #   - n_actions  = 9
    # Use those known values to reliably rearrange axes.
    n_features_known = len(feature_names)   # 5
    n_samples_known  = len(explain_set)     # 30

    sv = np.array(shap_values)
    print(f"  Raw shap_values shape: {sv.shape}")

    # Build a (n_samples, n_features, n_actions) array regardless of input layout
    if sv.ndim == 3:
        # identify which axis is n_features, n_samples, n_actions by matching sizes
        axes_map = {}   # size -> axis index
        for ax, sz in enumerate(sv.shape):
            axes_map[sz] = ax
        ax_samples  = axes_map.get(n_samples_known,  0)
        ax_features = axes_map.get(n_features_known, 1)
        ax_actions  = 3 - ax_samples - ax_features   # the remaining axis
        shap_array = sv.transpose(ax_samples, ax_features, ax_actions)
        # shap_array is now (n_samples, n_features, n_actions)
    elif sv.ndim == 2:
        # (n_samples, n_features) -- wrap with a single dummy action
        shap_array = sv[:, :, np.newaxis]
    else:
        shap_array = sv

    print(f"  Normalised shap_array shape: {shap_array.shape}  (n_samples, n_features, n_actions)")

    # mean-abs across actions axis (-1) -> (n_samples, n_features)
    mean_abs_shap = np.mean(np.abs(shap_array), axis=-1)
    print("SHAP values computed successfully.")

    # ── 6. Feature importance (global) ────────────────────────────
    global_importance = mean_abs_shap.mean(axis=0)          # (n_features,)
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": global_importance,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    importance_df.to_csv(ROOT / "reports/shap/feature_importance.csv", index=False)
    print("\nGlobal Feature Importance:")
    print(importance_df.to_string(index=False))

    # ── 7. SHAP Bar Plot ──────────────────────────────────────────
    fig_bar, ax_bar = plt.subplots(figsize=(8, 4))
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in importance_df["mean_abs_shap"]]
    ax_bar.barh(importance_df["feature"][::-1],
                importance_df["mean_abs_shap"][::-1],
                color=colors[::-1], edgecolor="white", height=0.6)
    ax_bar.set_xlabel("Mean |SHAP value| (aggregated across all Q-actions)", fontsize=11)
    ax_bar.set_title("Global Feature Importance — DQN Pricing Agent", fontsize=13, fontweight="bold")
    ax_bar.axvline(0, color="grey", linewidth=0.8)
    plt.tight_layout()
    bar_path = ROOT / "reports/figures/shap_bar_plot.png"
    fig_bar.savefig(bar_path, dpi=150)
    plt.close(fig_bar)
    print(f"\nSaved -> {bar_path}")

    # ── 8. SHAP Summary / Beeswarm Plot ───────────────────────────
    #
    # We pick the action index with highest average Q-value to produce the
    # most meaningful summary plot (i.e., the action the agent "prefers" most).
    #
    # shap_array: (n_samples, n_features, n_actions)
    # Pick action with highest mean Q-value contribution across all samples/features
    avg_q_per_action = np.mean(np.abs(shap_array), axis=(0, 1))   # (n_actions,)
    best_action_idx  = int(np.argmax(avg_q_per_action))
    shap_best_action = shap_array[:, :, best_action_idx]   # (n_samples, n_features)

    # Custom beeswarm / dot summary plot (avoids shap internal shape assertion)
    fig_summary, ax_sum = plt.subplots(figsize=(9, 5))
    cmap = plt.cm.RdYlGn
    for fi, fname in enumerate(feature_names):
        sv_col  = shap_best_action[:, fi]          # SHAP values for this feature
        fv_col  = explain_set[:, fi]               # raw feature values
        norm_fv = (fv_col - fv_col.min()) / ((fv_col.max() - fv_col.min()) + 1e-9)
        colors  = cmap(norm_fv)
        y_jitter = fi + np.random.uniform(-0.15, 0.15, size=len(sv_col))
        ax_sum.scatter(sv_col, y_jitter, c=colors, alpha=0.8, s=40, zorder=3)

    ax_sum.set_yticks(range(len(feature_names)))
    ax_sum.set_yticklabels(feature_names, fontsize=11)
    ax_sum.axvline(0, color="grey", linewidth=0.8)
    ax_sum.set_xlabel("SHAP value (impact on Q-value)", fontsize=11)
    ax_sum.set_title(
        f"SHAP Summary Plot — Action {best_action_idx} "
        f"(x{env.action_multipliers[best_action_idx]:.1f} multiplier)",
        fontsize=12, fontweight="bold"
    )
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    plt.colorbar(sm, ax=ax_sum, label="Feature value (low -> high)")
    ax_sum.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    summary_path = ROOT / "reports/figures/shap_summary_plot.png"
    fig_summary.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close(fig_summary)
    print(f"Saved -> {summary_path}")

    # ── 9. Local Force-Plot for one sample state ──────────────────
    #
    # A force plot shows how each feature pushed the Q-value prediction
    # above or below the baseline for a single observation.
    # We pick the state with the highest cumulative |SHAP| across all features.
    #
    sample_idx   = int(np.argmax(mean_abs_shap.sum(axis=1)))
    sample_state = explain_set[sample_idx]

    print(f"\nGenerating local force plot for sample index {sample_idx} ...")
    print(f"  State: {dict(zip(feature_names, sample_state.round(4)))}")

    shap_vals_sample = shap_best_action[sample_idx]      # (n_features,)
    # expected_value may be a scalar or a per-action array
    ev = explainer.expected_value
    if hasattr(ev, '__len__'):
        base_val = float(ev[best_action_idx])
    else:
        base_val = float(ev)

    # matplotlib waterfall-style force plot (no JS needed)
    fig_force, ax_force = plt.subplots(figsize=(9, 4))
    cumulative = base_val
    bar_starts, bar_widths, bar_colors, bar_labels = [], [], [], []

    for i, (fname, sv, fv) in enumerate(zip(feature_names, shap_vals_sample, sample_state)):
        bar_starts.append(cumulative)
        bar_widths.append(sv)
        bar_colors.append("#27ae60" if sv >= 0 else "#e74c3c")
        bar_labels.append(f"{fname}\n= {fv:.3f}")
        cumulative += sv

    bars = ax_force.barh(bar_labels, bar_widths, left=bar_starts,
                         color=bar_colors, edgecolor="white", height=0.5)
    ax_force.axvline(base_val,    color="grey",   linewidth=1.2, linestyle="--", label=f"Base value = {base_val:.3f}")
    ax_force.axvline(cumulative,  color="#2c3e50", linewidth=1.8, linestyle="-",  label=f"Prediction = {cumulative:.3f}")

    for bar, bw in zip(bars, bar_widths):
        xpos = bar.get_x() + bw / 2
        ax_force.text(xpos, bar.get_y() + bar.get_height() / 2,
                      f"{bw:+.4f}", ha="center", va="center",
                      color="white", fontsize=8, fontweight="bold")

    ax_force.set_xlabel("Q-value contribution", fontsize=11)
    ax_force.set_title(
        f"Local SHAP Force Plot — Sample State {sample_idx} "
        f"(Action {best_action_idx}, x{env.action_multipliers[best_action_idx]:.1f})",
        fontsize=12, fontweight="bold"
    )
    ax_force.legend(fontsize=9)
    plt.tight_layout()
    force_path = ROOT / "reports/figures/shap_force_plot.png"
    fig_force.savefig(force_path, dpi=150, bbox_inches="tight")
    plt.close(fig_force)
    print(f"Saved -> {force_path}")

    # ── 10. Save full SHAP matrix to CSV ──────────────────────────
    shap_df = pd.DataFrame(mean_abs_shap, columns=feature_names)
    shap_df.to_csv(ROOT / "reports/shap/shap_values.csv", index=False)
    print(f"Saved -> reports/shap/shap_values.csv")

    # ── 11. Final Summary ──────────────────────────────────────────
    top_feature = importance_df.iloc[0]["feature"]
    print("\n" + "=" * 55)
    print("  SHAP ANALYSIS COMPLETE")
    print("=" * 55)
    print(f"  Top influencing feature : {top_feature}")
    print(f"  SHAP bar plot           : {bar_path}")
    print(f"  SHAP summary plot       : {summary_path}")
    print(f"  SHAP force plot         : {force_path}")
    print(f"  Feature importance CSV  : reports/shap/feature_importance.csv")
    print("=" * 55)

    if top_feature == "norm_predicted_demand":
        print("\n[RESULT] The demand forecast is the PRIMARY driver of pricing "
              "decisions, validating the Stage 1 -> Stage 2 pipeline hypothesis.")
    else:
        print(f"\n[RESULT] '{top_feature}' is the primary driver. The agent may "
              "need more training for the forecast signal to dominate.")


if __name__ == "__main__":
    main()
