# Stage 1: Build the frontend
FROM node:20-slim as frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# Stage 2: Final image (deps installed at runtime via cache mount)
FROM python:3.13-slim
WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY requirements.txt .
COPY . .
COPY --from=frontend-builder /app/frontend/dist /app/static

EXPOSE 8000
CMD ["sh", "-c", "uv pip install --system -r requirements.txt && uvicorn main:app --host 0.0.0.0 --port 8000"]
