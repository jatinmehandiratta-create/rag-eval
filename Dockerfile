# syntax=docker/dockerfile:1

# ---- builder: resolve dependencies into a venv we can copy ----
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app

# Dependencies are their own layer, so a source edit does not reinstall the world.
COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv && uv pip install --python /opt/venv/bin/python -r pyproject.toml

COPY src/ ./src/
RUN uv pip install --python /opt/venv/bin/python --no-deps -e .

# ---- runtime: no uv, no build tools, no root ----
FROM python:3.12-slim AS runtime

RUN groupadd --system --gid 1001 app \
 && useradd --system --uid 1001 --gid app --create-home app

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=app:app src/ ./src/
COPY --chown=app:app corpus/ ./corpus/
COPY --chown=app:app evals/ ./evals/

USER app
EXPOSE 8000

# Reports degraded rather than failing hard, so a container with an empty index is
# visible as empty instead of silently restarting.
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; \
    sys.exit(0 if urllib.request.urlopen('http://localhost:8000/healthz', timeout=4).status==200 else 1)"

CMD ["uvicorn", "rag_eval.main:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "src"]
