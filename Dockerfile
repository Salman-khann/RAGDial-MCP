# RAGDial MCP: reproducible image, served over Streamable HTTP on :8000/mcp
#
#   docker build -t ragdial-mcp .                                # core (offline hash embedder, BM25, RRF)
#   docker build -t ragdial-mcp:ml --build-arg EXTRAS="ml pdf" . # + bge models, ChromaDB, PDF parsing
#
#   docker run --rm -p 127.0.0.1:8000:8000 \
#     -e RAGDIAL_AUTH_TOKEN="$(openssl rand -hex 32)" \
#     -v ragdial:/data -v /path/to/docs:/corpora:ro ragdial-mcp
#
# The server refuses to start without RAGDIAL_AUTH_TOKEN, because inside a container it must listen
# on 0.0.0.0. Clients send "Authorization: Bearer <token>". Only folders under /corpora (plus the
# bundled "@sample") can be ingested; change RAGDIAL_ALLOWED_ROOTS to widen that.

# base images pinned by digest for reproducible builds (bump deliberately)
FROM ghcr.io/astral-sh/uv:0.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

ARG EXTRAS=""
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    RAGDIAL_HOME=/data \
    RAGDIAL_ALLOWED_ROOTS=/corpora \
    HF_HOME=/data/hf \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    PATH="/app/.venv/bin:$PATH"

COPY --from=uv /uv /uvx /bin/
WORKDIR /app

# EXTRAS may list several extras, separated by spaces or commas: "ml pdf" or "ml,pdf"
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN extras=""; for e in $(echo "$EXTRAS" | tr ',' ' '); do extras="$extras --extra $e"; done; \
    uv sync --frozen --no-dev --no-install-project $extras

COPY src ./src
COPY sample_data ./sample_data
RUN extras=""; for e in $(echo "$EXTRAS" | tr ',' ' '); do extras="$extras --extra $e"; done; \
    uv sync --frozen --no-dev --no-editable $extras \
 && python -c "from ragdial_mcp.tokens import get_tokenizer as g; n = g().name; print(n); assert n.startswith('tiktoken'), 'tiktoken BPE download failed; the image would silently use the regex tokenizer'" \
 && useradd --system --uid 10001 --home-dir /data --shell /usr/sbin/nologin ragdial \
 && mkdir -p /data /corpora \
 && chown -R ragdial:ragdial /data /opt/tiktoken

USER ragdial
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
CMD ["ragdial-mcp", "--transport", "streamable-http", "--host", "0.0.0.0", "--port", "8000"]
