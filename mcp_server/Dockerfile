# syntax=docker/dockerfile:1
# Build context: the REPOSITORY ROOT (it reuses backend/app for models, retrieval and embeddings):
#   docker build -f mcp_server/Dockerfile .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf \
    PYTHONPATH=/app

RUN groupadd --system --gid 10001 app && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app
WORKDIR /app

# Identical early layers to backend/Dockerfile, so Docker's layer cache shares torch and the model between the two images.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY mcp_server/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')" \
 && chmod -R a+rX /opt/hf

COPY backend/app ./app
COPY mcp_server ./mcp_server
RUN chown -R app:app /app
USER app

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    MCP_SERVER_HOST=0.0.0.0 \
    MCP_SERVER_PORT=8001
EXPOSE 8001

# The MCP endpoint answers GET with an error by design, so health = "the port accepts connections".
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import socket, sys; socket.create_connection(('127.0.0.1', 8001), timeout=3).close()"

CMD ["python", "-m", "mcp_server.server", "--transport", "streamable-http"]
