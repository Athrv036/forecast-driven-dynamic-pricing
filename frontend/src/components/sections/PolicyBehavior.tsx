import { ShieldCheck, ArrowRightLeft } from 'lucide-react';

export const PolicyBehavior = () => {
  return (
    <div className="glass-card p-6 border-l-4 border-l-accent">
      <div className="flex items-center gap-2 mb-4 text-accent">
        <ShieldCheck size={24} />
        <h3 className="text-xl font-bold">Policy Equilibrium</h3>
      </div>
      
      <p className="text-sm text-foreground/80 mb-6 leading-relaxed">
        The Deep Q-Network has converged to a stable, conservative pricing strategy. 
        It strongly avoids price extremes and prefers maintaining prices close to the base value ($100), 
        only applying aggressive markdowns when inventory approaches catastrophic overstock relative to the remaining time.
      </p>

      <div className="space-y-3">
        <div className="flex items-start gap-3 p-3 bg-background/40 rounded-lg">
          <div className="mt-0.5 text-primary"><ArrowRightLeft size={16} /></div>
          <div>
            <h4 className="text-sm font-semibold mb-1">State Representation</h4>
            <p className="text-xs text-foreground/60">The policy maps a 5-dimensional normalized state (Price, Forecast, Inventory, Day, Time Left) into a 9-discrete action space.</p>
          </div>
        </div>
        
        <div className="flex items-start gap-3 p-3 bg-background/40 rounded-lg">
          <div className="mt-0.5 text-primary"><ArrowRightLeft size={16} /></div>
          <div>
            <h4 className="text-sm font-semibold mb-1">Reward Shaping</h4>
            <p className="text-xs text-foreground/60">Pace penalties and scarcity targeting ensure the agent doesn't prematurely deplete stock or hold excess inventory at the episode's end.</p>
          </div>
        </div>
      </div>
    </div>
  );
};
