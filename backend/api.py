from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Relative imports from the backend package
if __package__:
    from .schemas import PricingRequest, PricingResponse
    from .pricing_engine import predict_price
    from .shap_loader import get_shap_summary
    from .backtest_loader import get_backtest_summary
    from .validation_loader import get_validation_summary
    from .utils import get_project_metrics
else:  # Support uvicorn api:app --app-dir backend
    from schemas import PricingRequest, PricingResponse
    from pricing_engine import predict_price
    from shap_loader import get_shap_summary
    from backtest_loader import get_backtest_summary
    from validation_loader import get_validation_summary
    from utils import get_project_metrics

app = FastAPI(
    title="Dynamic Pricing API",
    description="RL-based pricing backend",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict-price", response_model=PricingResponse)
def api_predict_price(request: PricingRequest):
    return predict_price(request)

@app.get("/shap-summary")
def api_shap_summary():
    return get_shap_summary()

@app.get("/backtest-summary")
def api_backtest_summary():
    return get_backtest_summary()

@app.get("/validation-summary")
def api_validation_summary():
    return get_validation_summary()

@app.get("/project-metrics")
def api_project_metrics():
    return get_project_metrics()

@app.get("/health")
def health_check():
    return {"status": "ok"}
