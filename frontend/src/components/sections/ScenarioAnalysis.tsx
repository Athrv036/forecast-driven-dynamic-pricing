import { useEffect, useState } from 'react';
import { predictPrice } from '../../services/api';
import { Beaker } from 'lucide-react';

const inputs = [
  { name: 'High demand', inv: 20000, fc: 90, steps: 30 },
  { name: 'Overstock', inv: 80000, fc: 20, steps: 30 },
  { name: 'Balanced', inv: 50000, fc: 75, steps: 30 },
  { name: 'End of season', inv: 60000, fc: 15, steps: 5 },
];

export const ScenarioAnalysis = () => {
  const [scenarios, setScenarios] = useState<Array<typeof inputs[number] & {
    final: string; strategy: string;
  }>>([]);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    Promise.all(inputs.map(async input => {
      const result = await predictPrice({
        base_price: 100, inventory: input.inv, forecast: input.fc,
        day_of_week: 2, remaining_steps: input.steps,
      });
      return { ...input, final: '$' + result.recommended_price.toFixed(2),
        strategy: result.strategy_label };
    })).then(setScenarios).catch(() => setFailed(true));
  }, []);

  return (
    <div className="glass-card p-6 h-full flex flex-col">
      <div className="flex items-center gap-2 mb-6">
        <Beaker className="text-accent" size={24} />
        <h3 className="text-xl font-bold">Scenario Analysis</h3>
      </div>
      
      <p className="text-sm mb-3">{failed ? 'Scenario predictions unavailable.' :
        'Wednesday · $100 base · 30 days left, or 5 at end of season'}</p>
      <div className="overflow-x-auto flex-grow">
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b border-card-border text-foreground/60">
              <th className="pb-3 font-medium">Scenario</th>
              <th className="pb-3 font-medium text-right">Inv.</th>
              <th className="pb-3 font-medium text-right">Fcst</th>
              <th className="pb-3 font-medium text-right text-primary">Price</th>
              <th className="pb-3 font-medium text-right">Strategy</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-card-border/50">
            {scenarios.map((s, i) => (
              <tr key={i} className="hover:bg-foreground/5 transition-colors">
                <td className="py-4 font-medium">{s.name}</td>
                <td className="py-4 text-right font-mono text-foreground/80">{(s.inv/1000).toFixed(0)}k</td>
                <td className="py-4 text-right font-mono text-foreground/80">{s.fc}</td>
                <td className="py-4 text-right font-mono font-bold text-primary">{s.final}</td>
                <td className="py-4 text-right">
                  <span className={`text-xs px-2 py-1 rounded ${
                    s.strategy === 'Premium' ? 'bg-success/10 text-success' :
                    s.strategy === 'Discount' ? 'bg-danger/10 text-danger' :
                    'bg-primary/10 text-primary'
                  }`}>
                    {s.strategy}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
