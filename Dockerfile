FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-install-project
COPY src ./src
RUN uv sync --frozen --no-editable

ENV PATH="/app/.venv/bin:$PATH" AI_CONGRESS_DATA=/data
VOLUME /data
EXPOSE 8000
CMD ["ai-congress", "serve", "--host", "0.0.0.0"]
