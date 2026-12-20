export interface PricingRequest {
  base_price: number;
  inventory: number;
  forecast: number;
  day_of_week: number;
  remaining_steps: number;
}

export interface PricingResponse {
  raw_multiplier: number;
  adjusted_multiplier: number;
  recommended_price: number;
  strategy_label: string;
}

export interface ShapSummary {
  feature: string;
  mean_abs_shap: number;
}

export interface BacktestSummary {
  policies: Array<{
    Strategy: string;
    Total_Revenue: number;
    Total_Profit: number;
    Stockout_Days: number;
    Episode_Length: number;
  }>;
  dqn_revenue: number;
  static_revenue: number;
  revenue_lift_percentage: number;
}

export interface ValidationMetrics {
  Dataset?: string;
  Notes?: string;
  MAE?: number;
  RMSE?: number;
}

export interface ValidationSummary {
  retail_metrics: ValidationMetrics;
  instacart_metrics: ValidationMetrics;
}

export interface ProjectMetrics {
  forecast_mae: number;
  forecast_rmse: number;
  revenue_lift: number;
  total_revenue: number;
  best_multiplier: number;
}
