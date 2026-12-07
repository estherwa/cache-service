from dataclasses import dataclass
from typing import Protocol

from app.schemas import CompanyResearch, OutreachDraft, Qualification


@dataclass(frozen=True)
class LeadInput:
    company_name: str
    website: str | None = None
    notes: str | None = None


class AgentBackend(Protocol):
    """One method per specialised agent. The graph only depends on this interface,
    so the orchestration can be tested without calling a real model."""

    def research(self, lead: LeadInput) -> CompanyResearch: ...

    def qualify(self, lead: LeadInput, research: CompanyResearch) -> Qualification: ...

    def draft_outreach(
        self, lead: LeadInput, research: CompanyResearch, qualification: Qualification
    ) -> OutreachDraft: ...
