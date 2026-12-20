import { ShieldCheck, ArrowRightLeft } from 'lucide-react';

export const PolicyBehavior = () => {
  return (
    <div className="glass-card p-6 border-l-4 border-l-accent">
      <div className="flex items-center gap-2 mb-4 text-accent">
        <ShieldCheck size={24} />
        <h3 className="text-xl font-bold">How the policy works</h3>
      </div>
      
      <p className="text-sm text-foreground/80 mb-6 leading-relaxed">
        The network scores nine prices and selects the highest scoring action.
        The API serves that choice directly. Customer response is simulated.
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
            <p className="text-xs text-foreground/60">The agent earns margin on sales and pays for carrying stock and missing orders. Demand is less price sensitive during peaks.</p>
          </div>
        </div>
      </div>
    </div>
  );
};
