import { motion } from 'framer-motion';
import type { PricingResponse } from '../../types';
import { DollarSign, Percent, BrainCircuit, ActivitySquare } from 'lucide-react';
import { cn } from '../../lib/utils';

interface LiveRecommendationsProps {
  response: PricingResponse | null;
}

const MetricCard = ({ 
  title, 
  value, 
  subtitle, 
  icon: Icon, 
  colorClass, 
  delay 
}: { 
  title: string; 
  value: string; 
  subtitle: string; 
  icon: any; 
  colorClass: string; 
  delay: number 
}) => (
  <motion.div
    initial={{ opacity: 0, y: 20 }}
    animate={{ opacity: 1, y: 0 }}
    transition={{ duration: 0.5, delay }}
    className="glass-card p-6 flex items-start gap-4"
  >
    <div className={cn("p-3 rounded-xl mt-1", colorClass.replace('text-', 'bg-').replace('500', '500/20'))}>
      <Icon className={colorClass} size={24} />
    </div>
    <div>
      <p className="text-sm text-foreground/60 font-medium mb-1">{title}</p>
      <h3 className="text-3xl font-bold font-mono tracking-tight mb-2">{value}</h3>
      <p className="text-xs text-foreground/40">{subtitle}</p>
    </div>
  </motion.div>
);

export const LiveRecommendations = ({ response }: LiveRecommendationsProps) => {
  if (!response) {
    return (
      <div className="h-full flex items-center justify-center p-12 border-2 border-dashed border-card-border rounded-2xl text-foreground/40">
        <div className="text-center">
          <BrainCircuit size={48} className="mx-auto mb-4 opacity-50" />
          <p>Configure parameters and run the model to see live recommendations.</p>
        </div>
      </div>
    );
  }

  const isScarcity = response.adjusted_multiplier > 1;
  const isClearance = response.adjusted_multiplier < 1;

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
      <MetricCard
        title="Recommended Price"
        value={`$${response.recommended_price.toFixed(2)}`}
        subtitle="Optimized final price"
        icon={DollarSign}
        colorClass="text-primary"
        delay={0.1}
      />
      
      <MetricCard
        title="Adjusted Multiplier"
        value={`${response.adjusted_multiplier.toFixed(2)}x`}
        subtitle={`Raw RL: ${response.raw_multiplier.toFixed(2)}x`}
        icon={Percent}
        colorClass={isScarcity ? "text-success" : isClearance ? "text-danger" : "text-primary"}
        delay={0.2}
      />
      
      <div className="md:col-span-2 mt-2">
        <motion.div
          initial={{ opacity: 0, scale: 0.95 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.5, delay: 0.3 }}
          className={cn(
            "p-6 rounded-2xl border flex items-center gap-4",
            isScarcity ? "bg-success/10 border-success/30" : 
            isClearance ? "bg-danger/10 border-danger/30" : "bg-primary/10 border-primary/30"
          )}
        >
          <ActivitySquare size={32} className={
            isScarcity ? "text-success" : isClearance ? "text-danger" : "text-primary"
          } />
          <div>
            <h4 className="text-sm font-semibold mb-1 text-foreground/70">STRATEGY CLASSIFICATION</h4>
            <p className="text-xl font-bold tracking-tight">{response.strategy_label}</p>
          </div>
        </motion.div>
      </div>
    </div>
  );
};
