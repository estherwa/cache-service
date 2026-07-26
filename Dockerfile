# Multi-stage: dependencies are installed once into a virtualenv and only that venv is
# copied forward, so the runtime image carries no pip cache, no build toolchain and no
# wheels. It also means a code-only change reuses the cached dependency layer.
FROM python:3.12-slim AS builder

WORKDIR /build
COPY requirements.txt ./
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt


FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONFAULTHANDLER=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src

# Non-root, with a fixed high UID so the container works unchanged under a Kubernetes
# `runAsNonRoot` policy (which rejects images whose user resolves to 0).
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin cache

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY src/ ./src/

USER cache
EXPOSE 8000

# Readiness, not liveness: this is what tells the orchestrator the instance is still
# sweeping expired keys and is therefore still memory-bounded.
HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=2).status == 200 else 1)"

# Factory mode: importing the module has no side effects, the app is built on startup.
CMD ["uvicorn", "cacheservice.main:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--no-access-log", "--timeout-graceful-shutdown", "10"]
