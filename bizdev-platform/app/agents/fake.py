"""Deterministic agents with no model calls, for tests and offline demos.

Qualification score is driven by keywords in the notes so tests can steer routing:
notes containing "bad fit" score 20, everything else scores 80.
"""

from app.agents.base import LeadInput
from app.schemas import CompanyResearch, OutreachDraft, Qualification


class FakeBackend:
    def research(self, lead: LeadInput) -> CompanyResearch:
        return CompanyResearch(
            summary=f"{lead.company_name} is a B2B software company.",
            industry="Software",
            size_estimate="50-200 employees",
            signals=["Hiring ML engineers", "Recently raised a Series A"],
        )

    def qualify(self, lead: LeadInput, research: CompanyResearch) -> Qualification:
        bad = "bad fit" in (lead.notes or "").lower()
        return Qualification(
            score=20 if bad else 80,
            reasoning="Marked as a bad fit in the notes." if bad else "Strong AI hiring signals.",
            pain_points=[] if bad else ["Slow manual lead research"],
        )

    def draft_outreach(
        self, lead: LeadInput, research: CompanyResearch, qualification: Qualification
    ) -> OutreachDraft:
        return OutreachDraft(
            subject=f"An idea for {lead.company_name}",
            body=f"Hi {lead.company_name} team, I noticed {research.signals[0].lower()}...",
        )
