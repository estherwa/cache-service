"""FastAPI app: create leads, run the agent pipeline, approve or reject drafts.

MVP note: the pipeline runs inside the request (sync endpoints run in FastAPI's
threadpool). Phase 4 moves it to Celery workers so requests return immediately.
"""

from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents import AgentBackend, build_backend
from app.config import Settings, get_settings
from app.db import Database, Lead, LeadStatus
from app.graph import build_graph, thread_id_for
from app.schemas import ApprovalDecision, LeadCreate, LeadOut


def create_app(settings: Settings | None = None, backend: AgentBackend | None = None) -> FastAPI:
    settings = settings or get_settings()
    db = Database(settings.database_url)
    backend = backend or build_backend(settings)

    def on_update(lead_id: int, **fields: Any) -> None:
        with db.sessions() as s:
            lead = s.get(Lead, lead_id)
            if lead is None:
                return
            for k, v in fields.items():
                setattr(lead, k, v)
            s.commit()

    # MVP: paused runs live in memory, so a restart loses pending approvals.
    # Next step: langgraph-checkpoint-postgres, reusing the same database.
    graph = build_graph(backend, InMemorySaver(), on_update, settings.qualification_threshold)

    @asynccontextmanager
    async def lifespan(_: FastAPI):  # type: ignore[no-untyped-def]
        db.create_all()
        yield

    app = FastAPI(title="AI Business Development Platform", version="0.1.0", lifespan=lifespan)

    def get_session() -> Iterator[Session]:
        yield from db.session()

    DbSession = Annotated[Session, Depends(get_session)]

    def get_lead(lead_id: int, s: Session) -> Lead:
        lead = s.get(Lead, lead_id)
        if lead is None:
            raise HTTPException(404, "Lead not found")
        return lead

    def run(lead_id: int, graph_input: Any) -> None:
        config = {"configurable": {"thread_id": thread_id_for(lead_id)}}
        try:
            graph.invoke(graph_input, config)
        except Exception as exc:  # surfaced on the lead instead of a 500
            on_update(lead_id, status=LeadStatus.FAILED, error=f"{type(exc).__name__}: {exc}")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/leads", response_model=LeadOut, status_code=201)
    def create_lead(body: LeadCreate, s: DbSession) -> Lead:
        lead = Lead(**body.model_dump(), status=LeadStatus.NEW)
        s.add(lead)
        s.commit()
        run(lead.id, {"lead_id": lead.id, **body.model_dump()})
        s.refresh(lead)
        return lead

    @app.get("/leads", response_model=list[LeadOut])
    def list_leads(s: DbSession, status: LeadStatus | None = None) -> Any:
        q = select(Lead).order_by(Lead.id.desc())
        if status:
            q = q.where(Lead.status == status)
        return s.scalars(q).all()

    @app.get("/leads/{lead_id}", response_model=LeadOut)
    def read_lead(lead_id: int, s: DbSession) -> Lead:
        return get_lead(lead_id, s)

    @app.post("/leads/{lead_id}/approval", response_model=LeadOut)
    def decide(lead_id: int, body: ApprovalDecision, s: DbSession) -> Lead:
        lead = get_lead(lead_id, s)
        if lead.status != LeadStatus.PENDING_APPROVAL:
            raise HTTPException(409, f"Lead is {lead.status}, not pending approval")
        run(lead_id, Command(resume=body.model_dump()))
        s.refresh(lead)
        return lead

    @app.get("/stats")
    def stats(s: DbSession) -> dict[str, int]:
        counts = {st.value: 0 for st in LeadStatus}
        for (st,) in s.execute(select(Lead.status)):
            counts[st] = counts.get(st, 0) + 1
        counts["total"] = sum(counts.values())
        return counts

    return app


def app_factory() -> FastAPI:
    """Entry point for `uvicorn --factory app.main:app_factory`."""
    return create_app()
