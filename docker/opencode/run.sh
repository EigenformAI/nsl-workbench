#!/bin/sh
set -eu

# Start the tiny local SSE proxy (converts stream:true -> stream:false for NSL shim).
node /opt/nsl/sse_proxy.mjs &
PROXY_PID=$!
trap 'kill "$PROXY_PID" 2>/dev/null || true' EXIT

# Wait briefly for the local proxy to bind.
sleep 0.3

QUERY="$(cat /work/query.txt)"
OUT="/work/${OPENCODE_TRANSCRIPT:-transcript.jsonl}"

if [ -n "${OPENCODE_AGENT:-}" ]; then
  opencode run --standalone --auto --format json \
    --model "$OPENCODE_MODEL" \
    --agent "$OPENCODE_AGENT" \
    "$QUERY" > "$OUT"
else
  opencode run --standalone --auto --format json \
    --model "$OPENCODE_MODEL" \
    "$QUERY" > "$OUT"
fi
