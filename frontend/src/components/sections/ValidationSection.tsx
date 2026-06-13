import { useEffect, useState } from 'react';
import type { ValidationSummary } from '../../types';
import { getValidationSummary } from '../../services/api';
import { Database, ShoppingCart, Store } from 'lucide-react';

export const ValidationSection = () => {
  const [data, setData] = useState<ValidationSummary | null>(null);

  useEffect(() => {
    getValidationSummary().then(setData).catch(console.error);
  }, []);

  if (!data) return null;

  return (
    <div className="glass-card p-6">
      <div className="flex items-center gap-2 mb-6">
        <Database className="text-primary" size={24} />
        <h3 className="text-xl font-bold">External Validation</h3>
      </div>
      
      <p className="text-sm text-foreground/70 mb-6">
        The predictive models and policies were validated against unseen external datasets to ensure robust generalization.
      </p>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Retail Dataset */}
        <div className="p-4 rounded-xl border border-card-border bg-background/30">
          <div className="flex items-center gap-2 mb-3 text-primary">
            <Store size={18} />
            <h4 className="font-semibold">Retail Store Sales</h4>
          </div>
          <div className="space-y-2">
            <div className="flex justify-between text-sm">
              <span className="text-foreground/60">MAE</span>
              <span className="font-mono">{data.retail_metrics?.MAE?.toFixed(2) || 'N/A'}</span>
            </div>
            <div className="flex justify-between text-sm">
              <span className="text-foreground/60">RMSE</span>
              <span className="font-mono">{data.retail_metrics?.RMSE?.toFixed(2) || 'N/A'}</span>
            </div>
            <div className="mt-3 text-xs text-success bg-success/10 px-2 py-1 rounded inline-block">
              Strong temporal generalization
            </div>
          </div>
        </div>

        {/* Instacart Dataset */}
        <div className="p-4 rounded-xl border border-card-border bg-background/30">
          <div className="flex items-center gap-2 mb-3 text-accent">
            <ShoppingCart size={18} />
            <h4 className="font-semibold">Instacart Demand</h4>
          </div>
          <div className="space-y-2">
            <p className="text-sm text-foreground/80 leading-relaxed">
              Validated non-linear purchasing patterns. Peak demand correctly identified on weekends (Saturdays).
            </p>
            <div className="mt-3 text-xs text-accent bg-accent/10 px-2 py-1 rounded inline-block">
              Cross-domain pattern matching
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
