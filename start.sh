#!/bin/sh
# Starts AirQ Insight for local use: backend on port 8000, web app on http://localhost:3000. Ctrl+C stops both.
set -e
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
node -e 'const [a, b] = process.versions.node.split("."); process.exit(a > 20 || (a == 20 && b >= 9) ? 0 : 1)' 2>/dev/null \
  || { echo "Install Node.js 20.9 or newer first: https://nodejs.org"; exit 1; }

for port in 8000 3000; do
  if nc -z localhost $port 2>/dev/null; then echo "Port $port is in use. Stop that program first."; exit 1; fi
done

[ -f backend/.env ] || cp backend/.env.example backend/.env
[ -f frontend/.env.local ] || [ -f frontend/.env ] || cp frontend/.env.example frontend/.env.local
(cd backend && uv sync)
[ -d frontend/node_modules ] || (cd frontend && npm ci)

trap 'kill 0' EXIT INT TERM
(cd backend && exec uv run uvicorn app.main:app --host 127.0.0.1 --port 8000) &
(cd frontend && exec npm run dev) &
wait
