import { useState } from 'react';
import { HeroBanner } from './components/sections/HeroBanner';
import { ControlPanel } from './components/sections/ControlPanel';
import { LiveRecommendations } from './components/sections/LiveRecommendations';
import { ScenarioAnalysis } from './components/sections/ScenarioAnalysis';
import { PricingCharts } from './components/sections/PricingCharts';
import { ShapExplainability } from './components/sections/ShapExplainability';
import { BacktestResults } from './components/sections/BacktestResults';
import { ValidationSection } from './components/sections/ValidationSection';
import { PolicyBehavior } from './components/sections/PolicyBehavior';
import { Footer } from './components/layout/Footer';
import type { PricingRequest, PricingResponse } from './types';
import { predictPrice } from './services/api';

function App() {
  const [request, setRequest] = useState<PricingRequest>({
    base_price: 100,
    inventory: 50000,
    forecast: 50,
    day_of_week: 2,
    remaining_steps: 30
  });

  const [response, setResponse] = useState<PricingResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  const handleRunModel = async () => {
    setIsLoading(true);
    try {
      const res = await predictPrice(request);
      setResponse(res);
    } catch (error) {
      console.error("Failed to run model:", error);
      // Fallback for visual demo if backend is not reachable
      setResponse({
        raw_multiplier: 1.1,
        adjusted_multiplier: 1.2,
        recommended_price: request.base_price * 1.2,
        strategy_label: "Fallback / Demo Mode"
      });
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen p-4 md:p-8 lg:p-12 max-w-7xl mx-auto">
      <HeroBanner />
      
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 mb-12">
        {/* Left Column - Controls */}
        <div className="lg:col-span-4">
          <ControlPanel 
            request={request} 
            setRequest={setRequest} 
            onRunModel={handleRunModel} 
            isLoading={isLoading} 
          />
        </div>
        
        {/* Right Column - Results */}
        <div className="lg:col-span-8 space-y-6">
          <LiveRecommendations response={response} />
          
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <PricingCharts request={request} response={response} />
            <ShapExplainability />
          </div>
        </div>
      </div>

      <div className="mb-12">
        <BacktestResults />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-12">
        <ScenarioAnalysis />
        <div className="space-y-6">
          <ValidationSection />
          <PolicyBehavior />
        </div>
      </div>

      <Footer />
    </div>
  );
}

export default App;
