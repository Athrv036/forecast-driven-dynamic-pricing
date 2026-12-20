import { motion } from 'framer-motion';
import { Settings2, Play, Package, TrendingUp, Calendar, Clock } from 'lucide-react';
import type { PricingRequest } from '../../types';

interface ControlPanelProps {
  request: PricingRequest;
  setRequest: React.Dispatch<React.SetStateAction<PricingRequest>>;
  onRunModel: () => void;
  isLoading: boolean;
}

export const ControlPanel = ({ request, setRequest, onRunModel, isLoading }: ControlPanelProps) => {
  
  const handlePreset = (preset: Partial<PricingRequest>) => {
    setRequest(prev => ({ ...prev, ...preset }));
  };

  return (
    <div className="glass-card p-6 h-full flex flex-col">
      <div className="flex items-center gap-3 mb-6 border-b border-card-border pb-4">
        <div className="p-2 bg-primary/10 rounded-lg">
          <Settings2 className="text-primary" size={24} />
        </div>
        <h2 className="text-xl font-semibold">Pricing Controls</h2>
      </div>

      <div className="space-y-6 flex-grow">
        {/* Presets */}
        <div className="grid grid-cols-2 gap-2 mb-4">
          <button onClick={() => handlePreset({ forecast: 90, inventory: 20000 })} className="text-xs bg-foreground/5 hover:bg-primary/20 border border-foreground/10 hover:border-primary/50 transition-colors py-2 rounded-md">High Demand</button>
          <button onClick={() => handlePreset({ forecast: 20, inventory: 80000 })} className="text-xs bg-foreground/5 hover:bg-accent/20 border border-foreground/10 hover:border-accent/50 transition-colors py-2 rounded-md">Overstock</button>
          <button onClick={() => handlePreset({ forecast: 75, inventory: 50000 })} className="text-xs bg-foreground/5 hover:bg-success/20 border border-foreground/10 hover:border-success/50 transition-colors py-2 rounded-md">Balanced</button>
          <button onClick={() => handlePreset({ remaining_steps: 5, inventory: 60000, forecast: 15 })} className="text-xs bg-foreground/5 hover:bg-danger/20 border border-foreground/10 hover:border-danger/50 transition-colors py-2 rounded-md">End of Season</button>
        </div>

        {/* Inputs */}
        <div className="space-y-4">
          <div>
            <label className="flex justify-between text-sm text-foreground/70 mb-1">
              <span className="flex items-center gap-2"><span className="w-4 h-4 text-center">💲</span> Base Price</span>
              <span className="font-mono text-primary">${request.base_price}</span>
            </label>
            <input type="range" min="10" max="200" step="5" value={request.base_price} onChange={e => setRequest({...request, base_price: Number(e.target.value)})} className="w-full accent-primary" />
          </div>
          
          <div>
            <label className="flex justify-between text-sm text-foreground/70 mb-1">
              <span className="flex items-center gap-2"><Package size={14}/> Inventory</span>
              <span className="font-mono text-primary">{request.inventory.toLocaleString()} units</span>
            </label>
            <input type="range" min="0" max="100000" step="1000" value={request.inventory} onChange={e => setRequest({...request, inventory: Number(e.target.value)})} className="w-full accent-primary" />
          </div>

          <div>
            <label className="flex justify-between text-sm text-foreground/70 mb-1">
              <span className="flex items-center gap-2"><TrendingUp size={14}/> Forecast index</span>
              <span className="font-mono text-primary">{request.forecast} / 150</span>
            </label>
            <input type="range" min="0" max="150" step="5" value={request.forecast} onChange={e => setRequest({...request, forecast: Number(e.target.value)})} className="w-full accent-primary" />
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="flex items-center gap-2 text-sm text-foreground/70 mb-1">
                <Calendar size={14}/> Day
              </label>
              <select value={request.day_of_week} onChange={e => setRequest({...request, day_of_week: Number(e.target.value)})} className="w-full bg-background border border-card-border rounded-lg p-2 text-sm focus:outline-none focus:border-primary">
                <option value={0}>Monday</option>
                <option value={1}>Tuesday</option>
                <option value={2}>Wednesday</option>
                <option value={3}>Thursday</option>
                <option value={4}>Friday</option>
                <option value={5}>Saturday</option>
                <option value={6}>Sunday</option>
              </select>
            </div>
            <div>
              <label className="flex items-center gap-2 text-sm text-foreground/70 mb-1">
                <Clock size={14}/> Steps Left
              </label>
              <input type="number" min="1" max="60" value={request.remaining_steps} onChange={e => setRequest({...request, remaining_steps: Number(e.target.value)})} className="w-full bg-background border border-card-border rounded-lg p-2 text-sm focus:outline-none focus:border-primary" />
            </div>
          </div>
        </div>
      </div>

      <motion.button
        whileHover={{ scale: 1.02 }}
        whileTap={{ scale: 0.98 }}
        onClick={onRunModel}
        disabled={isLoading}
        className="mt-8 w-full py-4 rounded-xl font-bold flex items-center justify-center gap-2 bg-gradient-to-r from-primary to-accent text-white shadow-neon disabled:opacity-50 disabled:cursor-not-allowed transition-all"
      >
        {isLoading ? (
          <div className="w-6 h-6 border-2 border-white/30 border-t-white rounded-full animate-spin" />
        ) : (
          <>
            <Play size={20} />
            RUN PRICING MODEL
          </>
        )}
      </motion.button>
    </div>
  );
};
