#!/usr/bin/env bash
# fetch_docs_assets.sh — download pinned Swagger UI + ReDoc assets so /docs and
# /redoc are fully self-hosted (no CDN needed; works on offline/locked-down
# demo networks). The server auto-uses these files when present.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/static/swagger"
mkdir -p "$DIR"

SW=5.17.14      # keep in sync with _SWAGGER_VER in server.py
RD=2.1.5        # keep in sync with _REDOC_VER in server.py

curl -fsSL -o "$DIR/swagger-ui-bundle.js" \
  "https://cdn.jsdelivr.net/npm/swagger-ui-dist@${SW}/swagger-ui-bundle.js"
curl -fsSL -o "$DIR/swagger-ui.css" \
  "https://cdn.jsdelivr.net/npm/swagger-ui-dist@${SW}/swagger-ui.css"
curl -fsSL -o "$DIR/redoc.standalone.js" \
  "https://cdn.jsdelivr.net/npm/redoc@${RD}/bundles/redoc.standalone.js"

echo "Downloaded Swagger UI ${SW} + ReDoc ${RD} into:"
echo "  $DIR"
echo "Restart the server; /docs and /redoc will now load locally."
