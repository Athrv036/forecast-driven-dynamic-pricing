import { useEffect, useState } from 'react';
import type { ProjectMetrics, BacktestSummary } from '../../types';
import { getProjectMetrics, getBacktestSummary } from '../../services/api';
import { Trophy, TrendingUp } from 'lucide-react';


export const BacktestResults = () => {
  const [metrics, setMetrics] = useState<ProjectMetrics | null>(null);

  const [backtest, setBacktest] = useState<BacktestSummary | null>(null);

  useEffect(() => {
    getBacktestSummary().then(setBacktest).catch(console.error);
    getProjectMetrics().then(setMetrics).catch(console.error);
  }, []);

  if (!metrics) return null;

  return (
    <div className="glass-card p-6 relative overflow-hidden">
      <div className="absolute top-0 right-0 p-12 bg-accent/10 rounded-full blur-3xl -mr-10 -mt-10" />
      
      {backtest && (
        <div className="mb-8 overflow-x-auto">
          <h3 className="text-xl font-bold mb-3">RL simulation · {backtest.policies[0].Episode_Length} trading days</h3>
          <table className="w-full text-sm text-right">
            <thead><tr>
              <th className="text-left">Policy</th><th>Revenue</th><th>Profit</th><th>Stockout days</th>
            </tr></thead>
            <tbody>{backtest.policies.map(row => (
              <tr key={row.Strategy} className="border-t border-card-border">
                <td className="text-left py-2">{row.Strategy}</td>
                <td>{row.Total_Revenue.toLocaleString('en-US')}</td>
                <td>{row.Total_Profit.toLocaleString('en-US')}</td>
                <td>{row.Stockout_Days}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      )}
      <div className="flex items-center gap-2 mb-6">
        <Trophy className="text-accent" size={24} />
        <h3 className="text-xl font-bold">Ridge pricing simulation · 120 trading days</h3>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 relative z-10">
        <div className="p-5 rounded-xl bg-background/50 border border-card-border">
          <p className="text-sm text-foreground/60 mb-2">Simulated revenue index</p>
          <p className="text-3xl font-mono font-bold text-white mb-1">
            {Math.round(metrics.total_revenue).toLocaleString('en-US')}
          </p>
          <div className="flex items-center gap-1 text-xs text-success bg-success/10 w-fit px-2 py-1 rounded">
            <TrendingUp size={12} />
            <span>Capacity 4,500 · Elasticity 1.5</span>
          </div>
        </div>

        <div className="p-5 rounded-xl bg-background/50 border border-card-border relative overflow-hidden">
          <div className="absolute -right-4 -bottom-4 opacity-10">
            <TrendingUp size={100} />
          </div>
          <p className="text-sm text-foreground/60 mb-2">Difference vs best fixed price</p>
          <p className="text-3xl font-mono font-bold text-success mb-1">
            {metrics.revenue_lift > 0 ? '+' : ''}{metrics.revenue_lift}%
          </p>
          <p className="text-xs text-foreground/50">Best fixed multiplier {metrics.best_multiplier.toFixed(1)}×</p>
        </div>

        <div className="p-5 rounded-xl bg-background/50 border border-card-border">
          <p className="text-sm text-foreground/60 mb-2">Sales forecast error (RMSE)</p>
          <p className="text-3xl font-mono font-bold text-white mb-1">
            {metrics.forecast_rmse.toFixed(1)}
          </p>
          <p className="text-xs text-foreground/50">MAE: {metrics.forecast_mae.toFixed(1)}</p>
        </div>
      </div>
    </div>
  );
};
