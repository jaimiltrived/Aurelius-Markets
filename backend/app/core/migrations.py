from datetime import datetime, timezone
import logging
from typing import Callable, List, Tuple

from sqlalchemy import Engine, text

logger = logging.getLogger(__name__)


def _migration_0001_initial_schema(engine: Engine) -> None:
    from app.core.database import Base
    from app.models import db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)


def _migration_0002_registry_and_audit_indices(engine: Engine) -> None:
    stmts = [
        "CREATE INDEX IF NOT EXISTS ix_registry_ticker_stage ON model_registry (ticker, stage)",
        "CREATE INDEX IF NOT EXISTS ix_audit_ticker_cutoff ON prediction_audit_trail (ticker, data_cutoff_timestamp)",
        "CREATE INDEX IF NOT EXISTS ix_gov_ticker_created ON governance_events (ticker, created_at)",
    ]
    with engine.begin() as conn:
        for stmt in stmts:
            conn.execute(text(stmt))


def _migration_0003_universal_forecast_store(engine: Engine) -> None:
    from app.core.database import Base
    from app.models import db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    stmts = [
        "CREATE INDEX IF NOT EXISTS ix_univ_symbol_horizon ON universal_forecast_records (symbol, horizon_code, data_cutoff_timestamp)",
        "CREATE INDEX IF NOT EXISTS ix_univ_asset_class ON universal_forecast_records (asset_class, settled_at)",
    ]
    with engine.begin() as conn:
        for stmt in stmts:
            conn.execute(text(stmt))


def _migration_0004_ai_research_sessions(engine: Engine) -> None:
    from app.core.database import Base
    from app.models import db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    stmts = [
        "CREATE INDEX IF NOT EXISTS ix_research_session_ticker ON ai_research_sessions (ticker, updated_at)",
        "CREATE INDEX IF NOT EXISTS ix_research_turns_session ON ai_research_turns (session_id, created_at)",
    ]
    with engine.begin() as conn:
        for stmt in stmts:
            conn.execute(text(stmt))


def _migration_0005_data_observatory(engine: Engine) -> None:
    from app.core.database import Base
    from app.models import db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    stmts = [
        "CREATE INDEX IF NOT EXISTS ix_prov_symbol_ingested ON data_provenance_logs (symbol, ingested_at)",
    ]
    with engine.begin() as conn:
        for stmt in stmts:
            conn.execute(text(stmt))


def _migration_0006_institutional_backtests(engine: Engine) -> None:
    from app.core.database import Base
    from app.models import db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    stmts = [
        "CREATE INDEX IF NOT EXISTS ix_bt_runs_strategy_created ON institutional_backtest_runs (strategy_name, created_at)",
        "CREATE INDEX IF NOT EXISTS ix_bt_trades_run_exec ON institutional_backtest_trades (run_id, execution_date)",
    ]
    with engine.begin() as conn:
        for stmt in stmts:
            conn.execute(text(stmt))


def _migration_0007_global_equity_benchmarks(engine: Engine) -> None:
    from app.core.database import Base
    from app.models import db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    stmts = [
        "CREATE INDEX IF NOT EXISTS ix_ge_bench_version_created ON global_equity_benchmark_snapshots (model_version, created_at)",
    ]
    with engine.begin() as conn:
        for stmt in stmts:
            conn.execute(text(stmt))


def _migration_0008_pit_alpha_intelligence(engine: Engine) -> None:
    from app.core.database import Base
    from app.models import db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    stmts = [
        "CREATE INDEX IF NOT EXISTS ix_pit_fund_sym_pub ON pit_fundamental_records (symbol, publication_timestamp_utc, restatement_seq)",
        "CREATE INDEX IF NOT EXISTS ix_pit_news_sym_pub ON pit_news_events (symbol, publication_timestamp_utc)",
        "CREATE INDEX IF NOT EXISTS ix_const_hist_sym_eff ON equity_constituent_history (symbol, effective_from)",
    ]
    with engine.begin() as conn:
        for stmt in stmts:
            conn.execute(text(stmt))


MIGRATIONS: List[Tuple[str, str, Callable[[Engine], None]]] = [
    ("0001_initial_schema", "Create core research, MLOps registry, and audit tables", _migration_0001_initial_schema),
    ("0002_registry_and_audit_indices", "Add composite indices on registry, audit cutoff, and governance events", _migration_0002_registry_and_audit_indices),
    ("0003_universal_forecast_store", "Add universal multi-horizon forecast evaluation store table and indices", _migration_0003_universal_forecast_store),
    ("0004_ai_research_sessions", "Add persistent AI Financial Research Analyst session and turn audit tables", _migration_0004_ai_research_sessions),
    ("0005_data_observatory", "Add Data Observatory provenance ingestion ledger table and indices", _migration_0005_data_observatory),
    ("0006_institutional_backtests", "Add institutional backtesting run and trade fill persistence tables and indices", _migration_0006_institutional_backtests),
    ("0007_global_equity_benchmarks", "Add immutable global equity benchmark and model comparison snapshots table", _migration_0007_global_equity_benchmarks),
    ("0008_pit_alpha_intelligence", "Add point-in-time fundamental, news/event, and historical constituent tables", _migration_0008_pit_alpha_intelligence),
]


def run_migrations(engine: Engine) -> List[str]:
    """
    Execute pending forward-only database migrations tracked in `schema_migrations`.
    Returns the list of newly applied migration IDs.
    """
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version VARCHAR(64) PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                )
                """
            )
        )
        rows = conn.execute(text("SELECT version FROM schema_migrations")).fetchall()
        applied = {r[0] for r in rows}

    newly_applied: List[str] = []
    for version, description, fn in MIGRATIONS:
        if version in applied:
            continue
        logger.info("Applying database migration %s: %s", version, description)
        fn(engine)
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO schema_migrations (version, description, applied_at) VALUES (:v, :d, :ts)"
                ),
                {"v": version, "d": description, "ts": datetime.now(timezone.utc).isoformat()},
            )
        newly_applied.append(version)

    return newly_applied


def _downgrade_0008_pit_alpha_intelligence(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS ix_const_hist_sym_eff"))
        conn.execute(text("DROP INDEX IF EXISTS ix_pit_news_sym_pub"))
        conn.execute(text("DROP INDEX IF EXISTS ix_pit_fund_sym_pub"))
        conn.execute(text("DROP TABLE IF EXISTS equity_constituent_history"))
        conn.execute(text("DROP TABLE IF EXISTS pit_news_events"))
        conn.execute(text("DROP TABLE IF EXISTS pit_fundamental_records"))


def _downgrade_0007_global_equity_benchmarks(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS ix_ge_bench_version_created"))
        conn.execute(text("DROP TABLE IF EXISTS global_equity_benchmark_snapshots"))


def _downgrade_0006_institutional_backtests(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS ix_bt_trades_run_exec"))
        conn.execute(text("DROP INDEX IF EXISTS ix_bt_runs_strategy_created"))
        conn.execute(text("DROP TABLE IF EXISTS institutional_backtest_trades"))
        conn.execute(text("DROP TABLE IF EXISTS institutional_backtest_runs"))


def _downgrade_0005_data_observatory(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS ix_prov_symbol_ingested"))
        conn.execute(text("DROP TABLE IF EXISTS data_provenance_logs"))


def _downgrade_0004_ai_research_sessions(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS ix_research_turns_session"))
        conn.execute(text("DROP INDEX IF EXISTS ix_research_session_ticker"))
        conn.execute(text("DROP TABLE IF EXISTS ai_research_turns"))
        conn.execute(text("DROP TABLE IF EXISTS ai_research_sessions"))


def _downgrade_0003_universal_forecast_store(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS ix_univ_asset_class"))
        conn.execute(text("DROP INDEX IF EXISTS ix_univ_symbol_horizon"))
        conn.execute(text("DROP TABLE IF EXISTS universal_forecast_records"))


MIGRATION_DOWNGRADES: dict[str, Callable[[Engine], None]] = {
    "0008_pit_alpha_intelligence": _downgrade_0008_pit_alpha_intelligence,
    "0007_global_equity_benchmarks": _downgrade_0007_global_equity_benchmarks,
    "0006_institutional_backtests": _downgrade_0006_institutional_backtests,
    "0005_data_observatory": _downgrade_0005_data_observatory,
    "0004_ai_research_sessions": _downgrade_0004_ai_research_sessions,
    "0003_universal_forecast_store": _downgrade_0003_universal_forecast_store,
}


def rollback_last_migration(engine: Engine) -> str | None:
    """Roll back the most recently applied reversible migration and remove it from schema_migrations."""
    applied = get_applied_migrations(engine)
    if not applied:
        return None
    latest = applied[-1]["version"]
    down_fn = MIGRATION_DOWNGRADES.get(latest)
    if down_fn is None:
        raise ValueError(f"Migration '{latest}' has no reversible downgrade.")
    down_fn(engine)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM schema_migrations WHERE version = :v"), {"v": latest})
    return latest


def get_applied_migrations(engine: Engine) -> List[dict]:
    with engine.begin() as conn:
        rows = conn.execute(
            text("SELECT version, description, applied_at FROM schema_migrations ORDER BY version ASC")
        ).fetchall()
    return [{"version": r[0], "description": r[1], "applied_at": r[2]} for r in rows]
