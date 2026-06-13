

export const Footer = () => {
  return (
    <footer className="mt-16 py-8 border-t border-card-border/50 text-center text-sm text-foreground/50">
      <div className="max-w-4xl mx-auto flex flex-col md:flex-row justify-between items-center gap-4">
        <div>
          <p className="font-semibold text-foreground/70 mb-1">Dynamic Pricing Analytics Engine</p>
          <p className="text-xs">Machine Learning Capstone Project</p>
        </div>
        
        <div className="flex gap-4 text-xs">
          <span className="bg-background/50 px-3 py-1.5 rounded-full border border-card-border">Forecasting: Prophet + LSTM</span>
          <span className="bg-background/50 px-3 py-1.5 rounded-full border border-card-border">Decision Model: DQN</span>
          <span className="bg-background/50 px-3 py-1.5 rounded-full border border-card-border">UI: React + Tailwind</span>
        </div>
      </div>
    </footer>
  );
};
