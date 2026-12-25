# DispatchR Environment Server — HF Spaces Dockerfile
# Combines the slim build from the root fix with the HEALTHCHECK and
# PYTHONPATH conventions from the OpenEnv template.
#
# Design choices:
#   - python:3.11-slim (not openenv-base) → smaller image, faster build
#   - uv sync from uv.lock → the same versions CI tests
#   - single-stage (not multi-stage) → simpler
#   - USER 1000 → required by HF Spaces
#   - port 7860 → HF Spaces proxy port
#   - only runtime deps → no training libraries

FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

COPY --from=ghcr.io/astral-sh/uv:0.13.4 /uv /usr/local/bin/uv

# Install minimal system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl \
    && rm -rf /var/lib/apt/lists/*

# Create user (HF Spaces convention)
RUN useradd -m -u 1000 user
WORKDIR /app
USER 1000
ENV UV_PROJECT_ENVIRONMENT=/home/user/.venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
ENV PATH="/home/user/.venv/bin:${PATH}"
ENV PYTHONPATH="/app:$PYTHONPATH"
ENV ENABLE_WEB_INTERFACE=true

# Install ONLY the locked runtime dependencies (no training libs)
COPY --chown=user pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

# Copy environment code
COPY --chown=user . .

# Health check (from OpenEnv template)
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

# Expose the HF Spaces port
EXPOSE 7860

# Run the OpenEnv FastAPI server
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
