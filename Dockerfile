# syntax=docker/dockerfile:1
# Base image pinned to the same Python patch version as .python-version (3.11.18).
FROM python:3.11.18-slim AS builder

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install uv==0.11.32

WORKDIR /build
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
# --frozen: install exactly what uv.lock says (hashes verified), never re-resolve.
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.11.18-slim AS runtime

RUN useradd --create-home --uid 10001 appuser
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY configs ./configs
COPY data ./data
RUN mkdir -p /app/out /app/reports && chown appuser /app/out /app/reports
USER appuser
# No network access is needed at runtime.
CMD ["python", "-m", "voiceguard", "run"]
