# syntax=docker/dockerfile:1.7
# --- build: resolve and install dependencies with uv into a virtualenv -------------------------
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first: this layer is cached until pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project --extra anthropic
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra anthropic --no-editable

# --- runtime: only the virtualenv, as a non-root user ------------------------------------------
FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build --chown=app:app /app/.venv /app/.venv
# Sample document the public demo loads at start-up (only used when DOCQA_SEED_DIR is set).
COPY --chown=app:app demo /app/demo
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 DOCQA_DATABASE_URL=sqlite:////data/docqa.db
RUN mkdir /data && chown app:app /data
VOLUME /data
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["docqa", "serve", "--host", "0.0.0.0", "--port", "8000"]
