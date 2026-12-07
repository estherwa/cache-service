"""Settings, read from environment variables (prefix BIZDEV_) or a .env file."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BIZDEV_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://bizdev:bizdev@localhost:5432/bizdev"

    # "openai" runs the real agents (needs OPENAI_API_KEY in the environment).
    # "fake" uses deterministic stand-ins: handy for tests and for trying the flow offline.
    llm_backend: Literal["openai", "fake"] = "openai"
    openai_model: str = "gpt-4.1-mini"
    # Read from the standard OPENAI_API_KEY variable (no BIZDEV_ prefix), env or .env.
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")

    # Leads scoring below this (0-100) are disqualified and never reach outreach.
    qualification_threshold: int = 60

    # Who we are selling as. Agents use it to judge fit and write the message.
    seller_profile: str = (
        "We are a small consultancy that builds production AI agents and RAG systems "
        "for B2B SaaS companies."
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
