"""Framework-agnostic cache engine.

Nothing under ``cacheservice.core`` imports FastAPI or pydantic: the engine is a
plain library that can be embedded in-process, and the HTTP layer is one of its
possible front-ends. That separation is what makes the eviction and TTL logic
testable without spinning up a server.
"""
