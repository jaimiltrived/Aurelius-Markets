from pathlib import Path
from pydantic import ConfigDict
from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
CACHE_DIR = DATA_DIR / "cache"


class Settings(BaseSettings):
    PROJECT_NAME: str = "Aurelius Markets — Institutional Research & Market Intelligence"
    API_V1_PREFIX: str = "/api/v1"
    DATABASE_URL: str = f"sqlite:///{(DATA_DIR / 'market_intelligence.db').as_posix()}"
    DEFAULT_TICKERS: list[str] = ["SPY", "QQQ", "NVDA", "AAPL", "MSFT"]
    TRANSACTION_COST_BPS: float = 5.0
    MODEL_VERSION_TAG: str = "ens-xgb-hgb-gru-v2"
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
    LLAMA_DEFAULT_MODEL: str = "llama3.2-vision"
    LLAMA_API_KEY: str = ""
    API_ADMIN_KEY: str = "aurelius-local-admin"
    ALLOWED_MUTATION_ROLES: list[str] = ["admin", "mlops_operator"]

    model_config = ConfigDict(env_file=".env")


settings = Settings()

# Ensure required data directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
