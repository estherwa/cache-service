"""The specialised agents. `AgentBackend` is what the LangGraph orchestrator talks to."""

from app.agents.base import AgentBackend, LeadInput
from app.agents.fake import FakeBackend
from app.agents.openai_backend import OpenAIAgentsBackend

__all__ = ["AgentBackend", "FakeBackend", "LeadInput", "OpenAIAgentsBackend", "build_backend"]


def build_backend(settings) -> AgentBackend:  # type: ignore[no-untyped-def]
    if settings.llm_backend == "fake":
        return FakeBackend()
    return OpenAIAgentsBackend(
        model=settings.openai_model,
        seller_profile=settings.seller_profile,
        api_key=settings.openai_api_key,
    )
