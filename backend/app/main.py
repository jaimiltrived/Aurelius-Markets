from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.endpoints import analyst, audit, backtesting, mlops, observatory, predictions, telemetry, universal, v3_research
from app.core.config import settings
from app.core.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    try:
        from app.ml.global_equity_engine import load_production_global_equity_bundles
        load_production_global_equity_bundles()
    except Exception:
        pass
    try:
        from app.ml.autonomous_trainer import autonomous_coordinator
        autonomous_coordinator.start()
    except Exception:
        pass
    try:
        yield
    finally:
        try:
            from app.ml.autonomous_trainer import autonomous_coordinator
            autonomous_coordinator.stop()
        except Exception:
            pass


app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predictions.router, prefix=f"{settings.API_V1_PREFIX}/predictions", tags=["Predictions"])
app.include_router(audit.router, prefix=f"{settings.API_V1_PREFIX}/audit", tags=["Audit Trail"])
app.include_router(telemetry.router, prefix=f"{settings.API_V1_PREFIX}/analytics", tags=["Analytics & Telemetry"])
app.include_router(mlops.router, prefix=f"{settings.API_V1_PREFIX}/mlops", tags=["MLOps & Llama Analyst"])
app.include_router(v3_research.router, prefix=f"{settings.API_V1_PREFIX}/v3", tags=["Aurelius v3.0 Research"])
app.include_router(universal.router, prefix=f"{settings.API_V1_PREFIX}/universal", tags=["Universal Multi-Horizon Forecasting"])
app.include_router(analyst.router, prefix=f"{settings.API_V1_PREFIX}/analyst", tags=["Evidence-Grounded AI Research Analyst"])
app.include_router(observatory.router, prefix=f"{settings.API_V1_PREFIX}/observatory", tags=["Data Observatory & Market Providers"])
app.include_router(backtesting.router, prefix=f"{settings.API_V1_PREFIX}/backtesting", tags=["Institutional Backtesting Engine"])


@app.get("/health")
def health_check():
    return {"status": "ok", "service": settings.PROJECT_NAME}
