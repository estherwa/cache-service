"""Real agents built with the OpenAI Agents SDK.

Each agent has a narrow job and a typed `output_type`, so the SDK returns validated
Pydantic objects instead of free text. In phase 3 the research agent gets tools
(web search / MCP servers) and RAG over stored company documents.
"""

from agents import Agent, Runner, set_default_openai_key

from app.agents.base import LeadInput
from app.schemas import CompanyResearch, OutreachDraft, Qualification


def _describe(lead: LeadInput) -> str:
    parts = [f"Company: {lead.company_name}"]
    if lead.website:
        parts.append(f"Website: {lead.website}")
    if lead.notes:
        parts.append(f"Notes: {lead.notes}")
    return "\n".join(parts)


class OpenAIAgentsBackend:
    def __init__(self, model: str, seller_profile: str, api_key: str | None = None) -> None:
        if api_key:
            set_default_openai_key(api_key)
        self.research_agent = Agent(
            name="Research Agent",
            model=model,
            instructions=(
                "You research companies for a B2B sales team. From the information given, "
                "describe what the company does, its industry and approximate size, and list "
                "concrete signals that it may need outside help. Never invent facts: if you "
                "are unsure, say 'unknown'."
            ),
            output_type=CompanyResearch,
        )
        self.qualification_agent = Agent(
            name="Qualification Agent",
            model=model,
            instructions=(
                f"Seller profile: {seller_profile}\n"
                "Score from 0 to 100 how good a fit this company is for the seller. Explain "
                "your reasoning briefly and list the pain points the seller could address."
            ),
            output_type=Qualification,
        )
        self.outreach_agent = Agent(
            name="Outreach Agent",
            model=model,
            instructions=(
                f"Seller profile: {seller_profile}\n"
                "Write a short, personalised first cold email (under 120 words) that refers "
                "to one specific signal about the company and ends with a low-pressure "
                "question. No buzzwords, no fake familiarity."
            ),
            output_type=OutreachDraft,
        )

    def research(self, lead: LeadInput) -> CompanyResearch:
        result = Runner.run_sync(self.research_agent, _describe(lead))
        return result.final_output_as(CompanyResearch, raise_if_incorrect_type=True)

    def qualify(self, lead: LeadInput, research: CompanyResearch) -> Qualification:
        prompt = f"{_describe(lead)}\n\nResearch:\n{research.model_dump_json(indent=2)}"
        result = Runner.run_sync(self.qualification_agent, prompt)
        return result.final_output_as(Qualification, raise_if_incorrect_type=True)

    def draft_outreach(
        self, lead: LeadInput, research: CompanyResearch, qualification: Qualification
    ) -> OutreachDraft:
        prompt = (
            f"{_describe(lead)}\n\nResearch:\n{research.model_dump_json(indent=2)}"
            f"\n\nQualification:\n{qualification.model_dump_json(indent=2)}"
        )
        result = Runner.run_sync(self.outreach_agent, prompt)
        return result.final_output_as(OutreachDraft, raise_if_incorrect_type=True)
