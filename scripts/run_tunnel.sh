#!/usr/bin/env bash
# ==============================================================================
# Cloudflare Tunnel Runner: Exposes FastAPI backend (Port 8000)
# ==============================================================================
set -e

PORT=${1:-8000}

if [[ -z "${API_KEY:-}" && "${ALLOW_UNAUTHENTICATED_TUNNEL:-0}" != "1" ]]; then
    echo "❌ Refusing to expose port $PORT via public tunnel without API_KEY set." >&2
    echo "Export API_KEY='<secret>' for both the server and tunnel, or set ALLOW_UNAUTHENTICATED_TUNNEL=1 to override." >&2
    exit 1
fi

if ! command -v cloudflared &> /dev/null; then
    echo "❌ cloudflared is not installed."
    echo "Install on Linux/Codespaces: curl -LO https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb && sudo dpkg -i cloudflared-linux-amd64.deb"
    echo "Install on macOS: brew install cloudflared"
    exit 1
fi

echo "🌐 Starting Cloudflare Quick Tunnel to http://localhost:$PORT..."
cloudflared tunnel --url "http://localhost:$PORT"
