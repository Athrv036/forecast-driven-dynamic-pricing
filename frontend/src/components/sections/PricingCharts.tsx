import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import type { PricingRequest, PricingResponse } from '../../types';

interface PricingChartsProps {
  request: PricingRequest;
  response: PricingResponse | null;
}

export const PricingCharts = ({ request, response }: PricingChartsProps) => {
  if (!response) return null;

  const data = [
    { name: 'Base Price', price: request.base_price, fill: '#0ea5e9' },
    { name: 'Recommended', price: response.recommended_price, fill: '#8b5cf6' }
  ];

  const CustomTooltip = ({ active, payload }: any) => {
    if (active && payload && payload.length) {
      return (
        <div className="bg-background border border-card-border p-3 rounded-lg shadow-xl">
          <p className="text-sm text-foreground/70">{payload[0].payload.name}</p>
          <p className="font-mono font-bold text-lg text-primary">${payload[0].value.toFixed(2)}</p>
        </div>
      );
    }
    return null;
  };

  return (
    <div className="glass-card p-6 h-[300px] flex flex-col">
      <h3 className="text-lg font-semibold mb-4 text-foreground/80">Price Comparison</h3>
      <div className="flex-grow">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 20, right: 30, left: 0, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" vertical={false} />
            <XAxis dataKey="name" stroke="rgba(255,255,255,0.5)" tick={{fill: 'rgba(255,255,255,0.7)'}} axisLine={false} tickLine={false} />
            <YAxis stroke="rgba(255,255,255,0.5)" tick={{fill: 'rgba(255,255,255,0.5)'}} axisLine={false} tickLine={false} tickFormatter={(val) => `$${val}`} />
            <Tooltip content={<CustomTooltip />} cursor={{fill: 'rgba(255,255,255,0.05)'}} />
            <Bar dataKey="price" radius={[6, 6, 0, 0]} maxBarSize={60}>
              {data.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={entry.fill} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};
