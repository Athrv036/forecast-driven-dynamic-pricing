import { Beaker } from 'lucide-react';

export const ScenarioAnalysis = () => {
  const scenarios = [
    { name: "High Demand Spike", inv: 20000, fc: 90, rl: "1.30x", final: "$130.00", strategy: "Scarcity Pricing" },
    { name: "Overstock Clearance", inv: 80000, fc: 20, rl: "0.80x", final: "$80.00", strategy: "Clearance" },
    { name: "Balanced Market", inv: 50000, fc: 50, rl: "1.00x", final: "$100.00", strategy: "Neutral" },
    { name: "End-of-Season Push", inv: 60000, fc: 15, rl: "0.90x", final: "$90.00", strategy: "Clearance" }
  ];

  return (
    <div className="glass-card p-6 h-full flex flex-col">
      <div className="flex items-center gap-2 mb-6">
        <Beaker className="text-accent" size={24} />
        <h3 className="text-xl font-bold">Scenario Analysis</h3>
      </div>
      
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
                    s.strategy === 'Scarcity Pricing' ? 'bg-success/10 text-success' :
                    s.strategy === 'Clearance' ? 'bg-danger/10 text-danger' :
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
