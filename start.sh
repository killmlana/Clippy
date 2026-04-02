#!/bin/bash

cd "$(dirname "$0")"

# Wait for Docker daemon (up to 30s)
echo "Waiting for Docker daemon..."
for i in $(seq 1 30); do
  docker info > /dev/null 2>&1 && break
  sleep 1
done
if ! docker info > /dev/null 2>&1; then
  echo "ERROR: Docker daemon not available after 30s" >&2
  exit 1
fi

# Start Qdrant (if not already running)
if ! curl -s http://localhost:6333/healthz > /dev/null 2>&1; then
  echo "Starting Qdrant..."
  if docker ps -a --format '{{.Names}}' | grep -q '^clippy-qdrant$'; then
    docker start clippy-qdrant
  else
    docker run -d -p 6333:6333 -p 6334:6334 \
      -v /home/killmlana/windowsSata/Coding/Hackathon/Clippy_deprecated/qdrant_storage/qdrant_storage:/qdrant/storage \
      --name clippy-qdrant \
      qdrant/qdrant:latest
  fi
  echo "Waiting for Qdrant..."
  for i in $(seq 1 60); do
    curl -s http://localhost:6333/healthz > /dev/null 2>&1 && break
    sleep 1
  done
  if ! curl -s http://localhost:6333/healthz > /dev/null 2>&1; then
    echo "ERROR: Qdrant not healthy after 60s" >&2
    exit 1
  fi
  echo "Qdrant ready."
else
  echo "Qdrant already running."
fi

# Start backend
echo "Starting backend..."
source .venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

# Start frontend
echo "Starting frontend..."
cd frontend
npm run dev &
FRONTEND_PID=$!

echo ""
echo "Clippy is running:"
echo "  Frontend: http://localhost:5173"
echo "  Backend:  http://localhost:8000"
echo "  Qdrant:   http://localhost:6333"
echo ""
echo "Press Ctrl+C to stop."

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; echo 'Stopped.'" EXIT
wait
