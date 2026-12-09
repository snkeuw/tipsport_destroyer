# Lightweight Python 3.11 runtime for tennis-fair-pricer
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    API_WORKERS=2

# Install OpenMP runtime (required by LightGBM) and curl (for container healthchecks)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy build metadata, configs, SQL views, and package sources
COPY pyproject.toml ./
COPY configs/ ./configs/
COPY sql/ ./sql/
COPY src/ ./src/

# Ensure README.md exists for setuptools metadata before installing the package
RUN test -f README.md || touch README.md && pip install --no-cache-dir .

# Run container as a non-root user and prepare mount directory for runtime artifacts
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/artifacts \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "exec tennis-pricer serve-api --host 0.0.0.0 --port 8000 --workers \"${API_WORKERS}\""]
