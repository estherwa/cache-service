r"""LangGraph orchestrator.

    START -> research -> qualify --(score >= threshold)--> draft -> human_review -> END
                                 \--(score <  threshold)--> disqualify ----------> END

`human_review` calls `interrupt()`: the run pauses and its state is saved by the
checkpointer under the lead's thread id. The API resumes it later with
`Command(resume=<decision>)` when a person approves or rejects the draft.
"""

from collections.abc import Callable
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.base import AgentBackend, LeadInput
from app.db import LeadStatus
from app.schemas import CompanyResearch, OutreachDraft, Qualification

# Called after each step so progress is visible in the database (and the dashboard)
# while the graph is still running: on_update(lead_id, field=value, ...).
UpdateFn = Callable[..., None]


class LeadState(TypedDict, total=False):
    lead_id: int
    company_name: str
    website: str | None
    notes: str | None
    research: dict[str, Any]
    qualification: dict[str, Any]
    draft: dict[str, Any]
    status: str


def thread_id_for(lead_id: int) -> str:
    return f"lead-{lead_id}"


def build_graph(
    backend: AgentBackend,
    checkpointer: BaseCheckpointSaver,
    on_update: UpdateFn,
    threshold: int = 60,
):  # type: ignore[no-untyped-def]
    def lead_of(state: LeadState) -> LeadInput:
        return LeadInput(state["company_name"], state.get("website"), state.get("notes"))

    def research(state: LeadState) -> LeadState:
        on_update(state["lead_id"], status=LeadStatus.RESEARCHING)
        result = backend.research(lead_of(state)).model_dump()
        on_update(state["lead_id"], research=result)
        return {"research": result, "status": LeadStatus.RESEARCHING.value}

    def qualify(state: LeadState) -> LeadState:
        research_ = CompanyResearch.model_validate(state["research"])
        result = backend.qualify(lead_of(state), research_).model_dump()
        on_update(state["lead_id"], qualification=result)
        return {"qualification": result}

    def route_after_qualify(state: LeadState) -> Literal["draft", "disqualify"]:
        return "draft" if state["qualification"]["score"] >= threshold else "disqualify"

    def disqualify(state: LeadState) -> LeadState:
        on_update(state["lead_id"], status=LeadStatus.DISQUALIFIED)
        return {"status": LeadStatus.DISQUALIFIED.value}

    def draft(state: LeadState) -> LeadState:
        result = backend.draft_outreach(
            lead_of(state),
            CompanyResearch.model_validate(state["research"]),
            Qualification.model_validate(state["qualification"]),
        ).model_dump()
        on_update(state["lead_id"], draft=result, status=LeadStatus.PENDING_APPROVAL)
        return {"draft": result, "status": LeadStatus.PENDING_APPROVAL.value}

    def human_review(state: LeadState) -> LeadState:
        # Pauses here until resumed. Nothing above the interrupt has side effects,
        # because LangGraph re-runs this node from the top on resume.
        decision: dict[str, Any] = interrupt({"draft": state["draft"]})
        if not decision.get("approved"):
            on_update(
                state["lead_id"],
                status=LeadStatus.REJECTED,
                review_feedback=decision.get("feedback"),
            )
            return {"status": LeadStatus.REJECTED.value}
        final = OutreachDraft(
            subject=decision.get("subject") or state["draft"]["subject"],
            body=decision.get("body") or state["draft"]["body"],
        ).model_dump()
        on_update(
            state["lead_id"],
            status=LeadStatus.APPROVED,
            draft=final,
            review_feedback=decision.get("feedback"),
        )
        return {"draft": final, "status": LeadStatus.APPROVED.value}

    g = StateGraph(LeadState)
    g.add_node("research", research)
    g.add_node("qualify", qualify)
    g.add_node("disqualify", disqualify)
    g.add_node("draft", draft)
    g.add_node("human_review", human_review)
    g.add_edge(START, "research")
    g.add_edge("research", "qualify")
    g.add_conditional_edges("qualify", route_after_qualify)
    g.add_edge("draft", "human_review")
    g.add_edge("human_review", END)
    g.add_edge("disqualify", END)
    return g.compile(checkpointer=checkpointer)
