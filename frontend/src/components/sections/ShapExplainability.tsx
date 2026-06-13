import { useEffect, useState } from 'react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts';
import { getShapSummary } from '../../services/api';
import { Network } from 'lucide-react';

export const ShapExplainability = () => {
  const [data, setData] = useState<any[]>([]);

  useEffect(() => {
    getShapSummary().then(res => {
      // Sort and clean names
      const formatted = res.map(item => ({
        feature: item.feature.replace('norm_', '').replace(/_/g, ' ').toUpperCase(),
        importance: item.mean_abs_shap
      })).sort((a, b) => b.importance - a.importance).slice(0, 5);
      setData(formatted);
    }).catch(console.error);
  }, []);

  return (
    <div className="glass-card p-6 h-full flex flex-col">
      <div className="flex items-center gap-2 mb-4 text-primary">
        <Network size={20} />
        <h3 className="text-lg font-semibold">AI Decision Drivers (SHAP)</h3>
      </div>
      
      <p className="text-sm text-foreground/70 mb-6">
        Inventory levels and temporal features (Day of Week) consistently drive the majority of the agent's pricing adjustments.
      </p>

      <div className="flex-grow min-h-[250px]">
        {data.length > 0 ? (
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} layout="vertical" margin={{ top: 0, right: 20, left: 40, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" horizontal={true} vertical={false} />
              <XAxis type="number" stroke="rgba(255,255,255,0.5)" tick={{fill: 'rgba(255,255,255,0.5)', fontSize: 12}} axisLine={false} tickLine={false} />
              <YAxis dataKey="feature" type="category" width={100} stroke="rgba(255,255,255,0.5)" tick={{fill: 'rgba(255,255,255,0.8)', fontSize: 11}} axisLine={false} tickLine={false} />
              <Tooltip 
                cursor={{fill: 'rgba(255,255,255,0.05)'}} 
                contentStyle={{backgroundColor: '#050B14', borderColor: 'rgba(14, 165, 233, 0.3)', borderRadius: '8px'}}
                formatter={(value: any) => [Math.round(value).toLocaleString(), 'Importance']}
              />
              <Bar dataKey="importance" fill="#0ea5e9" radius={[0, 4, 4, 0]} maxBarSize={30} />
            </BarChart>
          </ResponsiveContainer>
        ) : (
          <div className="h-full flex items-center justify-center">
            <div className="animate-pulse flex space-x-4">
              <div className="flex-1 space-y-4 py-1">
                <div className="h-4 bg-primary/20 rounded w-3/4"></div>
                <div className="h-4 bg-primary/20 rounded w-1/2"></div>
                <div className="h-4 bg-primary/20 rounded w-5/6"></div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
