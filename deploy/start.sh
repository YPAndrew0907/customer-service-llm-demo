#!/bin/sh
# Render supplies PORT; keep one worker because each process owns the encoder and the FAQ bank.
set -eu
cd /app

case "${PORT:-10000}" in
  ''|*[!0-9]*) echo "PORT must be an integer between 1 and 65535" >&2; exit 1 ;;
esac
if [ "${PORT:-10000}" -lt 1 ] || [ "${PORT:-10000}" -gt 65535 ]; then
  echo "PORT must be an integer between 1 and 65535" >&2
  exit 1
fi

# --limit-concurrency counts every open connection, idle keep-alives and Render's health probe included, and
# answers the one over the limit with an immediate plain 503. A visitor's trace waits up to 20 s for the encoder and
# a reply up to 20 s for the encoder plus 25 s for one of LLMDEMO_HOSTED_CONCURRENCY (default 6) hosted-call
# permits, each on one open connection that holds no worker thread. At most 40 requests wait at once
# (MAX_WAITING in backend/llmdemo/hosted_reply.py); one more is answered "busy" at once and closes its connection.
# 40 waiting + 1 encoder holder + 6 calls in flight leaves 17 of these 64 connections for health probes, page loads
# and keep-alives. Change this number and MAX_WAITING together.
exec python -m uvicorn llmdemo.server:app \
  --app-dir /app/backend \
  --host 0.0.0.0 \
  --port "${PORT:-10000}" \
  --workers 1 \
  --limit-concurrency 64 \
  --timeout-keep-alive 5
