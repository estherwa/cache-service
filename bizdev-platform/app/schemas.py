"""Structured outputs exchanged between agents, and the API's request/response models."""

from datetime import datetime

from pydantic import BaseModel, Field


# ---- agent outputs ---------------------------------------------------------------
class CompanyResearch(BaseModel):
    summary: str = Field(description="What the company does, in two or three sentences.")
    industry: str
    size_estimate: str = Field(description="e.g. '10-50 employees', or 'unknown'.")
    signals: list[str] = Field(description="Facts that suggest a need for what we sell.")


class Qualification(BaseModel):
    score: int = Field(ge=0, le=100, description="Fit with our offer, 0-100.")
    reasoning: str
    pain_points: list[str]


class OutreachDraft(BaseModel):
    subject: str
    body: str


# ---- API -------------------------------------------------------------------------
class LeadCreate(BaseModel):
    company_name: str = Field(min_length=1, max_length=200)
    website: str | None = None
    notes: str | None = Field(default=None, description="Anything we already know.")


class ApprovalDecision(BaseModel):
    approved: bool
    # Optional human edits to the draft before it is approved.
    subject: str | None = None
    body: str | None = None
    feedback: str | None = None


class LeadOut(BaseModel):
    id: int
    company_name: str
    website: str | None
    notes: str | None
    status: str
    research: CompanyResearch | None
    qualification: Qualification | None
    draft: OutreachDraft | None
    review_feedback: str | None
    error: str | None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}
