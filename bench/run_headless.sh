#!/bin/sh
# Starts serve.py, runs bench/headless.py with the given args, stops the server.
cd "$(dirname "$0")/.." && python3 serve.py >/dev/null 2>&1 & S=$!
sleep 1; python3 -u bench/headless.py "$@"; R=$?; kill $S; exit $R
