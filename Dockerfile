# SurgOS (CPU). Builds the web UI, installs the package and runs the server on :8765.
FROM node:20-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 SURGOS_WORKSPACE=/workspace
WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE requirements-lock.txt ./
COPY src ./src
COPY docs ./docs
COPY configs ./configs
RUN pip install -r requirements-lock.txt && pip install --no-deps -e ".[server]"
COPY --from=ui /ui/dist ./frontend/dist
VOLUME /workspace
EXPOSE 8765
# `docker run -p 8765:8765 surgos` serves the UI; run `surgos demo` inside the container to populate it.
CMD ["surgos", "serve", "--host", "0.0.0.0", "--port", "8765"]
