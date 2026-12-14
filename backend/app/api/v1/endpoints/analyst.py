import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import OperatorContext, require_mlops_operator
from app.ml.ai_analyst import run_evidence_grounded_research
from app.ml.asset_adapters import resolve_universal_adapter
from app.models.db_models import ResearchSession, ResearchTurn

router = APIRouter()


class AnalystHoldingIn(BaseModel):
    ticker: str
    weight: float = Field(..., gt=0.0)


class AnalystQueryRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=32)
    question: str = Field(..., min_length=3, max_length=1500)
    session_id: Optional[str] = None
    holdings: Optional[List[AnalystHoldingIn]] = None
    base_currency: str = Field("USD", pattern="^(USD|INR|GBP|EUR|JPY|LOCAL)$")
    ollama_url: Optional[str] = None
    model_name: Optional[str] = None
    save_session: bool = True


@router.post("/query")
def query_ai_analyst(req: AnalystQueryRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Milestone 6: Execute evidence-grounded AI financial research orchestrator,
    verify numeric claims against retrieved backend evidence, and persist turn history.
    """
    spec = resolve_universal_adapter(req.ticker)
    clean_ticker = spec.canonical_symbol

    session_obj: Optional[ResearchSession] = None
    prior_turns_ctx: List[Dict[str, Any]] = []

    if req.session_id:
        session_obj = (
            db.query(ResearchSession)
            .filter(ResearchSession.session_id == req.session_id)
            .first()
        )
        if session_obj is None:
            raise HTTPException(status_code=404, detail="Research session not found.")
        turns = (
            db.query(ResearchTurn)
            .filter(ResearchTurn.session_id == session_obj.session_id)
            .order_by(ResearchTurn.created_at.asc())
            .all()
        )
        prior_turns_ctx = [
            {"question": t.question, "intent": t.intent, "created_at": t.created_at.isoformat()}
            for t in turns
        ]

    holdings_list = (
        [{"ticker": h.ticker, "weight": h.weight} for h in req.holdings]
        if req.holdings
        else None
    )

    result = run_evidence_grounded_research(
        ticker=clean_ticker,
        question=req.question,
        db=db,
        holdings=holdings_list,
        base_currency=req.base_currency,
        prior_turns=prior_turns_ctx,
        ollama_url=req.ollama_url,
        model_name=req.model_name,
    )

    session_id_out = req.session_id or ""
    turn_id_out = ""

    if req.save_session:
        now = datetime.now(timezone.utc)
        cutoff_dt = datetime.fromisoformat(result["data_cutoff_utc"])
        if session_obj is None:
            title_snippet = req.question.strip()[:72] + ("..." if len(req.question.strip()) > 72 else "")
            session_obj = ResearchSession(
                ticker=clean_ticker,
                title=f"{clean_ticker}: {title_snippet}",
                base_currency=req.base_currency,
                last_data_cutoff_timestamp=cutoff_dt,
                last_model_version=result["model_version"],
                created_at=now,
                updated_at=now,
            )
            db.add(session_obj)
            db.commit()
            db.refresh(session_obj)
        else:
            session_obj.last_data_cutoff_timestamp = cutoff_dt
            session_obj.last_model_version = result["model_version"]
            session_obj.updated_at = now

        resp_summary = {
            "executive_answer": result["executive_answer"],
            "historical_facts": result["historical_facts"],
            "model_forecasts": result["model_forecasts"],
            "simulations": result["simulations"],
            "ai_interpretations": result["ai_interpretations"],
            "invalidation_triggers": result["invalidation_triggers"],
            "evidence_gaps": result["evidence_gaps"],
            "unverified_claims_blocked": result["unverified_claims_blocked"],
        }
        ev_bundle = {
            "citations": result["evidence_citations"],
            "data_cutoff_utc": result["data_cutoff_utc"],
            "model_version": result["model_version"],
            "dataset_hash": result["dataset_hash"],
            "payload": result["grounded_evidence_payload"],
        }

        turn = ResearchTurn(
            session_id=session_obj.session_id,
            ticker=clean_ticker,
            question=req.question,
            intent=result["intent"],
            model_used=result["model_used"],
            evidence_status=result["evidence_status"],
            all_numeric_claims_grounded=bool(result["all_numeric_claims_grounded"]),
            response_json=json.dumps(resp_summary, default=str),
            evidence_bundle_json=json.dumps(ev_bundle, default=str),
        )
        db.add(turn)
        db.commit()
        db.refresh(turn)
        session_id_out = session_obj.session_id
        turn_id_out = turn.turn_id

    return {
        "session_id": session_id_out,
        "turn_id": turn_id_out,
        **result,
    }


@router.get("/sessions")
def list_research_sessions(
    ticker: Optional[str] = Query(None),
    limit: int = Query(25, ge=1, le=100),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    query = db.query(ResearchSession)
    if ticker:
        spec = resolve_universal_adapter(ticker)
        query = query.filter(ResearchSession.ticker == spec.canonical_symbol)

    sessions = query.order_by(ResearchSession.updated_at.desc()).limit(limit).all()
    items: List[Dict[str, Any]] = []
    for s in sessions:
        turn_count = db.query(ResearchTurn).filter(ResearchTurn.session_id == s.session_id).count()
        items.append(
            {
                "session_id": s.session_id,
                "ticker": s.ticker,
                "title": s.title,
                "base_currency": s.base_currency,
                "last_model_version": s.last_model_version,
                "last_data_cutoff_utc": s.last_data_cutoff_timestamp.isoformat() if s.last_data_cutoff_timestamp else None,
                "turn_count": turn_count,
                "created_at": s.created_at.isoformat(),
                "updated_at": s.updated_at.isoformat(),
            }
        )
    return {"total_sessions": len(items), "sessions": items}


@router.get("/sessions/{session_id}")
def get_research_session(session_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    s = db.query(ResearchSession).filter(ResearchSession.session_id == session_id).first()
    if s is None:
        raise HTTPException(status_code=404, detail="Research session not found.")

    turns = (
        db.query(ResearchTurn)
        .filter(ResearchTurn.session_id == session_id)
        .order_by(ResearchTurn.created_at.asc())
        .all()
    )
    return {
        "session_id": s.session_id,
        "ticker": s.ticker,
        "title": s.title,
        "base_currency": s.base_currency,
        "last_model_version": s.last_model_version,
        "last_data_cutoff_utc": s.last_data_cutoff_timestamp.isoformat() if s.last_data_cutoff_timestamp else None,
        "turns": [
            {
                "turn_id": t.turn_id,
                "question": t.question,
                "intent": t.intent,
                "model_used": t.model_used,
                "evidence_status": t.evidence_status,
                "all_numeric_claims_grounded": t.all_numeric_claims_grounded,
                "created_at": t.created_at.isoformat(),
                "response": json.loads(t.response_json),
                "evidence_bundle": json.loads(t.evidence_bundle_json),
            }
            for t in turns
        ],
    }


@router.get("/sessions/{session_id}/export")
def export_research_session_report(
    session_id: str,
    download: bool = Query(True),
    db: Session = Depends(get_db),
):
    s = db.query(ResearchSession).filter(ResearchSession.session_id == session_id).first()
    if s is None:
        raise HTTPException(status_code=404, detail="Research session not found.")
    turns = (
        db.query(ResearchTurn)
        .filter(ResearchTurn.session_id == session_id)
        .order_by(ResearchTurn.created_at.asc())
        .all()
    )

    lines = [
        f"# Aurelius Markets — Evidence-Grounded AI Research Report ({s.ticker})",
        "",
        f"- **Session ID:** `{s.session_id}`",
        f"- **Model Version:** `{s.last_model_version or 'N/A'}`",
        f"- **Data Cutoff (UTC):** `{s.last_data_cutoff_timestamp.isoformat() if s.last_data_cutoff_timestamp else 'N/A'}`",
        "",
    ]
    for idx, t in enumerate(turns, start=1):
        resp = json.loads(t.response_json)
        ev = json.loads(t.evidence_bundle_json)
        lines.extend(
            [
                f"## Turn {idx}: {t.question}",
                f"*Intent: `{t.intent}` | Evidence Status: `{t.evidence_status}` | Synthesizer: `{t.model_used}`*",
                "",
                "### Executive Answer",
                resp.get("executive_answer", ""),
                "",
                "### Historical Facts",
                *[f"- {x}" for x in resp.get("historical_facts", [])],
                "",
                "### Calibrated Model Forecasts",
                *[f"- {x}" for x in resp.get("model_forecasts", [])],
                "",
                "### Digital Twin Simulations (SIMULATION_ONLY)",
                *[f"- {x}" for x in resp.get("simulations", [])],
                "",
                "### Citations",
                *[
                    f"- **[{c['citation_id']}]** {c['title']} (`{c['source_module']}` | source=`{c['data_source']}` | cutoff=`{c['data_cutoff_utc']}` | hash=`{c['dataset_hash']}`)"
                    for c in ev.get("citations", [])
                ],
                "",
            ]
        )

    safe_sym = s.ticker.replace("^", "IDX_")
    headers = {"Content-Disposition": f'attachment; filename="{safe_sym}_analyst_session.md"'} if download else {}
    return Response(content="\n".join(lines), media_type="text/markdown; charset=utf-8", headers=headers)


@router.delete("/sessions/{session_id}")
def delete_research_session(
    session_id: str,
    _operator: OperatorContext = Depends(require_mlops_operator),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    s = db.query(ResearchSession).filter(ResearchSession.session_id == session_id).first()
    if s is None:
        raise HTTPException(status_code=404, detail="Research session not found.")
    db.query(ResearchTurn).filter(ResearchTurn.session_id == session_id).delete()
    db.delete(s)
    db.commit()
    return {"deleted": True, "session_id": session_id}
