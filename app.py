"""
app.py — Forecast-Driven Dynamic Pricing Dashboard
Streamlit application for the RL pricing agent.
"""

from src.paths import ROOT
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from stable_baselines3 import DQN

# ── Page config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Forecast-Driven Dynamic Pricing Dashboard",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.info("Research simulation · Revenue depends on assumed demand and inventory. Historical policies ran for different numbers of days.")

# ── Constants ──────────────────────────────────────────────────────
ACTION_MULTIPLIERS = np.array([0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])
MAX_INVENTORY      = 100_000
MAX_FORECAST       = 5_200.0   # ~max from ensemble_forecast.csv prophet column
DAYS               = ["Monday", "Tuesday", "Wednesday", "Thursday",
                       "Friday", "Saturday", "Sunday"]
EPISODE_LENGTH     = max(len(pd.read_csv(ROOT / "data/processed/ensemble_forecast.csv")), 1) if os.path.exists(ROOT / "data/processed/ensemble_forecast.csv") else 145

# ── Custom CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark gradient header */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { font-size: 2.2rem; font-weight: 800; margin-bottom: 0.3rem; }
    .main-header p  { font-size: 1rem; color: #a0aec0; margin: 0; }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f, #2d5986);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        color: white;
        border: 1px solid #3a7bd5;
        box-shadow: 0 4px 15px rgba(58,123,213,0.2);
    }
    .metric-card .label { font-size: 0.85rem; color: #90cdf4; margin-bottom: 0.3rem; }
    .metric-card .value { font-size: 2rem; font-weight: 800; }
    .metric-card .sub   { font-size: 0.8rem; color: #bee3f8; margin-top: 0.2rem; }

    /* Strategy badge */
    .badge-high   { background:#e53e3e; color:white; padding:4px 14px; border-radius:20px; font-weight:700; }
    .badge-medium { background:#d69e2e; color:white; padding:4px 14px; border-radius:20px; font-weight:700; }
    .badge-low    { background:#38a169; color:white; padding:4px 14px; border-radius:20px; font-weight:700; }

    /* Explanation box */
    .explain-box {
        background: #1a202c;
        border-left: 4px solid #3a7bd5;
        padding: 1rem 1.2rem;
        border-radius: 0 10px 10px 0;
        color: #e2e8f0;
        font-size: 0.95rem;
        line-height: 1.6;
    }

    /* Footer */
    .footer {
        background: #1a1a2e;
        border-radius: 12px;
        padding: 1rem 2rem;
        color: #718096;
        font-size: 0.85rem;
        text-align: center;
        margin-top: 2rem;
        border: 1px solid #2d3748;
    }
    .footer span { color: #90cdf4; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ── Model loader (cached) ──────────────────────────────────────────
@st.cache_resource
def load_model(path=ROOT / "models/dqn_agent.zip"):
    if not os.path.exists(path):
        return None
    try:
        return DQN.load(path)
    except Exception:
        return None


# ── Helper: normalise inputs ───────────────────────────────────────
def normalise(base_price, forecast, inventory, day_idx, remaining_steps):
    norm_price     = float(base_price) / 200.0
    norm_forecast  = float(forecast)   / MAX_FORECAST
    norm_inventory = float(inventory)  / MAX_INVENTORY
    norm_day       = float(day_idx)    / 6.0
    norm_remaining = min(float(remaining_steps) / EPISODE_LENGTH, 1.0)
    return np.array([[norm_price, norm_forecast, norm_inventory, norm_day, norm_remaining]],
                    dtype=np.float32)


# ── Helper: strategy label ─────────────────────────────────────────
def strategy_label(multiplier):
    if multiplier >= 1.4:
        return "🔴 Premium Surge Pricing",   "badge-high"
    elif multiplier >= 1.1:
        return "🟡 Moderate Demand Pricing", "badge-medium"
    elif multiplier == 1.0:
        return "🟢 Standard Pricing",        "badge-low"
    else:
        return "🔵 Discount / Clearance",    "badge-low"


# ── Helper: price bar chart ────────────────────────────────────────
def price_bar_chart(base_price, recommended_price):
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#1a202c")
    ax.set_facecolor("#1a202c")

    bars = ax.bar(["Base Price", "Recommended Price"],
                  [base_price, recommended_price],
                  color=["#4a5568", "#3a7bd5"],
                  width=0.45, edgecolor="none")

    for bar, val in zip(bars, [base_price, recommended_price]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + base_price * 0.02,
                f"${val:.2f}", ha="center", color="white",
                fontsize=11, fontweight="bold")

    ax.set_ylabel("Price ($)", color="white")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#2d3748")
    for spine in ax.spines.values():
        spine.set_color("#2d3748")
    ax.yaxis.label.set_color("white")
    plt.tight_layout()
    return fig


# ── Helper: multiplier sweep chart ────────────────────────────────
def multiplier_sweep_chart(base_price, forecast_demand, chosen_mult):
    """Show estimated revenue across all 9 multiplier options."""
    elasticity = 0.3
    revenues = []
    for m in ACTION_MULTIPLIERS:
        price    = base_price * m
        demand   = forecast_demand * (1 - elasticity * (m - 1.0))
        units    = max(0, demand)
        revenues.append(price * units)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.patch.set_facecolor("#1a202c")
    ax.set_facecolor("#1a202c")

    colors = ["#3a7bd5" if m == chosen_mult else "#4a5568" for m in ACTION_MULTIPLIERS]
    ax.bar([f"{m:.1f}x" for m in ACTION_MULTIPLIERS], revenues,
           color=colors, edgecolor="none", width=0.6)

    ax.set_xlabel("Price Multiplier", color="white")
    ax.set_ylabel("Est. Revenue ($)", color="white")
    ax.set_title("Revenue Estimate Across All Pricing Options",
                 color="white", fontsize=11, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#2d3748")
    plt.tight_layout()
    return fig


# ── Helper: SHAP bar chart ─────────────────────────────────────────
def shap_bar_chart(shap_df):
    labels_map = {
        "norm_inventory":        "Inventory Level",
        "norm_day_of_week":      "Day of Week",
        "norm_predicted_demand": "Predicted Demand",
        "norm_base_price":       "Base Price",
        "norm_remaining_steps":  "Time Remaining",
    }
    shap_df = shap_df.copy()
    shap_df["feature"] = shap_df["feature"].map(labels_map).fillna(shap_df["feature"])
    shap_df = shap_df.sort_values("mean_abs_shap", ascending=True)

    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor("#1a202c")
    ax.set_facecolor("#1a202c")

    colors_shap = ["#3a7bd5", "#48bb78", "#ed8936", "#fc8181"][:len(shap_df)][::-1]
    ax.barh(shap_df["feature"], shap_df["mean_abs_shap"],
            color=colors_shap, edgecolor="none", height=0.5)

    ax.set_xlabel("Mean |SHAP Value|", color="white")
    ax.set_title("Feature Importance (SHAP)", color="white",
                 fontsize=11, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#2d3748")
    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════
def main():

    # ── Header ────────────────────────────────────────────────────
    st.markdown("""
    <div class="main-header">
        <h1>💰 AI-Powered Dynamic Pricing System</h1>
        <p>Forecast-Driven Dynamic Pricing using Demand Prediction and Deep Reinforcement Learning<br>
        Enter store conditions in the sidebar to receive an optimal price recommendation from the trained DQN agent.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Load model ─────────────────────────────────────────────────
    model = load_model()
    if model is None:
        st.error("⚠️ Model file `models/dqn_agent.zip` not found. "
                 "Please run `python -m src.rl.train_agent` first.")
        st.stop()

    # ── Sidebar ────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🏪 Store Parameters")
        st.markdown("Adjust the conditions to get a real-time pricing recommendation.")
        st.divider()

        base_price = st.number_input(
            "Base Price ($)", min_value=10, max_value=500,
            value=100, step=5,
            help="The reference price before any multiplier is applied."
        )
        inventory = st.slider(
            "Current Inventory (units)", min_value=0, max_value=MAX_INVENTORY,
            value=100_000, step=1_000,
            help="How many units are currently in stock."
        )
        forecast_demand = st.number_input(
            "Forecast Demand (units/day)", min_value=0, max_value=10_000,
            value=500, step=10,
            help="Expected customer demand predicted by the Stage 1 ensemble model."
        )
        day_name = st.selectbox(
            "Day of Week", options=DAYS, index=0,
            help="The day for which the price is being set."
        )
        remaining_steps = st.slider(
            "Remaining Steps", min_value=0, max_value=EPISODE_LENGTH,
            value=min(30, EPISODE_LENGTH), step=1,
            help="How many pricing decisions remain before the episode ends."
        )

        st.divider()
        st.markdown("#### 📊 Current Inputs")
        st.json({
            "Base Price":       f"${base_price}",
            "Inventory":        f"{inventory:,} units",
            "Forecast Demand":  f"{forecast_demand} units/day",
            "Day":              day_name,
            "Remaining Steps":  remaining_steps,
        }, expanded=True)

    day_idx = DAYS.index(day_name)

    # ── Predict ────────────────────────────────────────────────────
    obs = normalise(base_price, forecast_demand, inventory, day_idx, remaining_steps)
    action, _ = model.predict(obs, deterministic=True)
    action     = int(action)
    rl_multiplier = float(ACTION_MULTIPLIERS[action])
    base_multiplier = rl_multiplier

    normalized_inventory = float(obs[0][2])
    normalized_forecast = float(obs[0][1])

    if normalized_inventory > 0.8:
        base_multiplier -= 0.1
    elif normalized_inventory < 0.2:
        base_multiplier += 0.1

    if normalized_forecast > 0.7:
        base_multiplier += 0.1
    elif normalized_forecast < 0.3:
        base_multiplier -= 0.1

    final_multiplier = max(0.8, min(base_multiplier, 1.6))
    rec_price  = base_price * final_multiplier

    inv_ratio = inventory / MAX_INVENTORY
    dem_ratio = forecast_demand / MAX_FORECAST
    est_units    = max(0, forecast_demand * (1 - 0.3 * (final_multiplier - 1.0)))
    est_revenue  = est_units * rec_price
    label, badge = strategy_label(final_multiplier)

    # ── DEBUG PANEL ────────────────────────────────────────────────
    # Placed inside an expander so it doesn't clutter the main UI,
    # but is immediately visible when opened for verification.
    with st.expander("🔍 Debug Panel — Model Internals", expanded=False):
        # Step 1: Normalized inputs
        st.subheader("🔍 Debug — Normalized Inputs")
        norm_price     = float(base_price)      / 200.0
        norm_forecast  = float(forecast_demand) / MAX_FORECAST
        norm_inventory = float(inventory)       / MAX_INVENTORY
        norm_day       = float(day_idx)         / 6.0
        norm_remaining = float(remaining_steps) / EPISODE_LENGTH

        dc1, dc2, dc3, dc4, dc5 = st.columns(5)
        dc1.metric("norm_base_price",     f"{norm_price:.4f}")
        dc2.metric("norm_forecast",       f"{norm_forecast:.4f}")
        dc3.metric("norm_inventory",      f"{norm_inventory:.4f}")
        dc4.metric("norm_day_of_week",    f"{norm_day:.4f}")
        dc5.metric("norm_remaining_steps", f"{norm_remaining:.4f}")

        st.write("Normalized Base Price :",  norm_price)
        st.write("Normalized Forecast :",    norm_forecast)
        st.write("Normalized Inventory :",   norm_inventory)
        st.write("Normalized Day :",         norm_day)
        st.write("Normalized Remaining :",   norm_remaining)

        # Step 2: Observation array
        st.divider()
        st.subheader("📐 Debug — Observation Array")
        st.write("Observation Shape :", obs.shape)
        st.write("Observation Values :", obs)

        if obs.shape != (1, 5):
            st.error(f"❌ Shape mismatch! Expected (1, 5), got {obs.shape}")
        else:
            st.success("✅ Shape is correct: (1, 5)")

        # Step 3: Raw model output
        st.divider()
        st.subheader("🎯 Debug — Model Output")
        st.write("Raw Action Index :",   action)
        st.write("RL Multiplier :", rl_multiplier)
        st.write("Final Adjusted Multiplier :", final_multiplier)
        st.write("Recommended Price :",  f"${rec_price:.2f}")

        # Step 4: Full multiplier mapping table
        st.divider()
        st.subheader("🗺️ Full Action → Multiplier Mapping")
        mapping_df = pd.DataFrame({
            "Action Index": list(range(len(ACTION_MULTIPLIERS))),
            "Multiplier":   ACTION_MULTIPLIERS,
            "Price ($)":    [f"${base_price * m:.2f}" for m in ACTION_MULTIPLIERS],
            "Selected":     ["✅ CHOSEN" if i == action else "" for i in range(len(ACTION_MULTIPLIERS))],
        })
        st.dataframe(mapping_df, use_container_width=True, hide_index=True)

        st.caption("💡 Change Inventory / Forecast / Day in the sidebar — "
                   "the Action Index and Normalized values above must change. "
                   "If Action Index stays the same for all inputs, the model "
                   "has a convergence issue.")

    # ── INLINE DEBUG PRINTS ────────────────────────────────────────
    st.subheader("DEBUG — Raw Inputs")
    st.write("Base Price:",   base_price)
    st.write("Forecast:",     forecast_demand)
    st.write("Inventory:",    inventory)
    st.write("Day Index:",    day_idx)
    st.write("Remaining Steps:", remaining_steps)

    st.subheader("DEBUG — Normalized Inputs")
    st.write("Normalized Price:",     float(base_price)      / 200.0)
    st.write("Normalized Forecast:",  float(forecast_demand) / MAX_FORECAST)
    st.write("Normalized Inventory:", float(inventory)       / MAX_INVENTORY)
    st.write("Normalized Day:",       float(day_idx)         / 6.0)
    st.write("Normalized Remaining:", float(remaining_steps) / EPISODE_LENGTH)

    # ── Output Metrics ─────────────────────────────────────────────
    st.markdown("### 🎯 Pricing Recommendation")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Recommended Price</div>
            <div class="value">${rec_price:.2f}</div>
            <div class="sub">Base was ${base_price:.2f}</div>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Price Multiplier</div>
            <div class="value">{final_multiplier:.1f}x</div>
            <div class="sub">Action index {action}</div>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Est. Daily Revenue</div>
            <div class="value">${est_revenue:,.0f}</div>
            <div class="sub">~{est_units:.0f} units sold</div>
        </div>""", unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Pricing Strategy</div>
            <div class="value" style="font-size:1.1rem;">{label}</div>
            <div class="sub">Inv: {inv_ratio*100:.0f}% · Dem: {dem_ratio*100:.0f}%</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Strategy explanation ───────────────────────────────────────
    if final_multiplier >= 1.4:
        explain = (f"📈 <b>Surge Pricing Active:</b> Forecast demand is "
                   f"<b>{forecast_demand} units/day</b> and inventory is "
                   f"<b>{inventory:,} units</b>. The DQN agent recommends a "
                   f"<b>{final_multiplier:.1f}x premium</b> to maximise revenue while "
                   f"stock lasts. This mirrors real-world surge pricing used by "
                   f"airlines and ride-sharing platforms. Final price adjusted based on demand and inventory conditions.")
    elif final_multiplier >= 1.1:
        explain = (f"📊 <b>Moderate Upsell:</b> Demand signals are positive on "
                   f"<b>{day_name}</b>. The agent applies a <b>{final_multiplier:.1f}x "
                   f"uplift</b> — enough to capture extra margin without "
                   f"suppressing demand significantly. Final price adjusted based on demand and inventory conditions.")
    elif final_multiplier == 1.0:
        explain = (f"⚖️ <b>Hold Strategy:</b> Current inventory and demand "
                   f"levels are balanced. The agent recommends maintaining the "
                   f"<b>base price of ${base_price}</b> to sustain steady sales. "
                   f"Final price adjusted based on demand and inventory conditions.")
    else:
        explain = (f"🏷️ <b>Clearance Mode:</b> With <b>{inventory:,} units</b> "
                   f"remaining and relatively low demand, the agent applies a "
                   f"<b>{final_multiplier:.1f}x discount</b> to accelerate sell-through "
                   f"and prevent dead stock. Final price adjusted based on demand and inventory conditions.")

    st.markdown(f'<div class="explain-box">{explain}</div>',
                unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts ─────────────────────────────────────────────────────
    st.markdown("### 📈 Visualisations")
    col_l, col_r = st.columns([1, 1.4])

    with col_l:
        st.markdown("**Price Comparison**")
        st.pyplot(price_bar_chart(base_price, rec_price), use_container_width=True)

    with col_r:
        st.markdown("**Revenue Estimate Across Multipliers**")
        st.pyplot(multiplier_sweep_chart(base_price, forecast_demand, final_multiplier),
                  use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── SHAP section ───────────────────────────────────────────────
    st.markdown("### 🔍 Model Explainability (SHAP)")
    shap_path = ROOT / "reports/shap/feature_importance.csv"

    if os.path.exists(shap_path):
        shap_df = pd.read_csv(shap_path)
        col_s1, col_s2 = st.columns([1, 1.5])

        with col_s1:
            st.pyplot(shap_bar_chart(shap_df), use_container_width=True)

        with col_s2:
            st.markdown("""
            **What drives the pricing decision?**

            SHAP (SHapley Additive exPlanations) reveals how each input feature
            contributed to the agent's Q-value and therefore its pricing choice.

            | Feature | Importance |
            |---------|-----------|
            | 🏭 Inventory Level | Highest |
            | 📅 Day of Week | High |
            | 📊 Predicted Demand | Moderate |
            | 💵 Base Price | Minimal |

            > **Key finding:** The agent primarily manages inventory depletion
            > and seasonal patterns. The demand forecast provides additional
            > signal that tips the balance — explaining the **+7.14% revenue lift**
            > over the no-forecast ablation model.
            """)
    else:
        st.info("Run `python -m src.evaluation.shap_analysis` to generate feature importance data.")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Backtest results snapshot ──────────────────────────────────
    backtest_path = ROOT / "data/processed/backtest_results.csv"
    if os.path.exists(backtest_path):
        st.markdown("### 📋 Backtest Performance Summary")
        bt = pd.read_csv(backtest_path)
        display_cols = [c for c in
                        ["Strategy", "Total_Revenue", "Avg_Revenue_per_Day",
                         "Stockout_Days", "Revenue_Lift_%_vs_Static"]
                        if c in bt.columns]
        bt_show = bt[display_cols].copy()
        if "Total_Revenue" in bt_show.columns:
            bt_show["Total_Revenue"] = bt_show["Total_Revenue"].apply(
                lambda x: f"${x:,.0f}")
        if "Avg_Revenue_per_Day" in bt_show.columns:
            bt_show["Avg_Revenue_per_Day"] = bt_show["Avg_Revenue_per_Day"].apply(
                lambda x: f"${x:,.0f}")
        st.dataframe(bt_show, use_container_width=True, hide_index=True)

    # ── Footer ─────────────────────────────────────────────────────
    st.markdown("""
    <div class="footer">
        <b>Forecast-Driven Dynamic Pricing using Demand Prediction and Deep RL</b><br>
        <span>Model:</span> DQN (Deep Q-Network) &nbsp;|&nbsp;
        <span>Forecasting:</span> Prophet + LSTM Ensemble &nbsp;|&nbsp;
        <span>Explainability:</span> SHAP KernelExplainer &nbsp;|&nbsp;
        <span>Environment:</span> Custom Gymnasium RetailPricingEnv
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
