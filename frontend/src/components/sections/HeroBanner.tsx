import { motion } from 'framer-motion';
import { Activity, Sparkles } from 'lucide-react';

export const HeroBanner = () => {
  return (
    <div className="relative overflow-hidden mb-12 rounded-3xl neon-border glass-card p-10 md:p-16">
      <div className="absolute top-0 right-0 -mr-20 -mt-20 w-72 h-72 rounded-full bg-primary/20 blur-[100px] pointer-events-none" />
      <div className="absolute bottom-0 left-0 -ml-20 -mb-20 w-72 h-72 rounded-full bg-accent/20 blur-[100px] pointer-events-none" />
      
      <div className="relative z-10 flex flex-col items-center text-center">
        <motion.div 
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
          className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-primary/10 border border-primary/30 text-primary text-sm font-medium mb-6"
        >
          <Activity size={16} className="animate-pulse" />
          <span>Research simulation</span>
        </motion.div>
        
        <motion.h1 
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.1 }}
          className="text-4xl md:text-5xl lg:text-6xl font-extrabold tracking-tight mb-6 bg-clip-text text-transparent bg-gradient-to-r from-foreground via-primary/80 to-accent"
        >
          Forecast-Driven Dynamic Pricing
        </motion.h1>
        
        <motion.p 
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.2 }}
          className="text-xl md:text-2xl text-foreground/80 max-w-3xl font-light mb-8"
        >
          Explore DQN price choices under assumed demand. Historical simulations span different time periods and do not measure real revenue gains.
        </motion.p>
        
        <motion.div
          initial={{ opacity: 0, scale: 0.9 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.6, delay: 0.3 }}
          className="flex items-center gap-2 text-foreground/60 text-sm bg-background/50 px-4 py-2 rounded-lg border border-foreground/10"
        >
          <Sparkles size={16} className="text-accent" />
          <span>Deep Q-Network + Transformer Ensembles + SHAP Interpretability</span>
        </motion.div>
      </div>
    </div>
  );
};
