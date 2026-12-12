from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.endpoints import audit, mlops, predictions, telemetry, v3_research
from app.core.config import settings
from app.core.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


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


@app.get("/health")
def health_check():
    return {"status": "ok", "service": settings.PROJECT_NAME}
