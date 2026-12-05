FROM node:22-bookworm-slim AS frontend
WORKDIR /build/web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
COPY src/ ./src/
COPY serve.py ./
RUN uv sync --frozen --no-dev
COPY --from=frontend /build/web/dist ./web/dist
ENV ORBITFORGE_DATA_DIR=/data
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "python", "serve.py", "--host", "0.0.0.0"]
