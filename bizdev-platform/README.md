# AI Business Development Platform

A multi-agent system that researches companies, qualifies them as leads, drafts
personalised outreach and waits for a human to approve it before anything goes out.

Portfolio project. It lives next to the cache service in this repository but is a
separate product with its own dependencies.

## Architecture (phase 1, MVP)

```
POST /leads ─▶ LangGraph orchestrator
                 research ─▶ qualify ──score ≥ threshold──▶ draft ─▶ human_review (interrupt)
                                     └─score < threshold──▶ disqualify
POST /leads/{id}/approval ─▶ resumes the paused graph with Command(resume=...)
```

| Piece | Where | Role |
|---|---|---|
| LangGraph | `app/graph.py` | Orchestrator: state, routing, human-in-the-loop pause/resume |
| OpenAI Agents SDK | `app/agents/openai_backend.py` | Research, Qualification and Outreach agents with typed outputs |
| FastAPI | `app/main.py` | REST API |
| PostgreSQL + SQLAlchemy | `app/db.py` | Leads, their status and each agent's result |
| Pytest | `tests/` | Graph routing and API flow, using deterministic fake agents |

The graph only depends on the `AgentBackend` interface (`app/agents/base.py`), so tests
and offline demos swap in `FakeBackend` without touching the orchestration.

Lead statuses: `new → researching → pending_approval → approved | rejected`,
or `disqualified`, or `failed` (the error is stored on the lead).

## Run it

```bash
cp .env.example .env          # put your OPENAI_API_KEY in .env
docker compose up --build     # API on http://localhost:8001/docs
```

No key yet? Set `BIZDEV_LLM_BACKEND=fake` in `.env` to run the whole flow offline.

```bash
curl -X POST localhost:8001/leads -H 'content-type: application/json' \
  -d '{"company_name": "Acme", "website": "https://acme.example"}'
curl -X POST localhost:8001/leads/1/approval -H 'content-type: application/json' \
  -d '{"approved": true, "body": "optional edited text"}'
curl localhost:8001/stats
```

## Tests

```bash
pip install -e '.[dev]' && pytest
```

## Roadmap

1. **MVP** (this): LangGraph + OpenAI Agents SDK + FastAPI + Postgres + human approval.
2. **Dashboard**: React + TypeScript view of agents, leads and the approval queue.
3. **Knowledge and tools**: LangChain RAG over company documents in pgvector; MCP
   servers for web search, CRM and email.
4. **Production**: Celery + Redis workers, Postgres checkpointer (paused runs survive
   restarts), Sentry, agent evaluations, AWS deployment.

Known MVP limits: the pipeline runs inside the HTTP request, and paused runs are kept
in memory, so a restart loses pending approvals. Both are fixed in phase 4.
