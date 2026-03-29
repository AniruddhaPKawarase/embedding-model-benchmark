# Stage 1: Build dependencies
FROM python:3.11-slim AS builder

WORKDIR /app

COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --prefix=/install .

# Stage 2: Runtime
FROM python:3.11-slim AS runtime

LABEL maintainer="Embedding Benchmark Contributors"
LABEL description="Embedding Model Benchmark for RAG pipelines"

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY src/ ./src/
COPY data/ ./data/

# Non-root user for security
RUN useradd --create-home --shell /bin/bash benchuser
USER benchuser

ENTRYPOINT ["python", "-m", "src.main"]
CMD ["--models", "all", "--dataset", "data/sample_queries.json"]
