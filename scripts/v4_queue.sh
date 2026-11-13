#!/bin/sh
# v4 Step 0 rebuild: run each "<exp file>|<description>" line in turn on the CPU (queued behind the CPU lock).
cd "$(dirname "$0")/.." || exit 1
while IFS='|' read -r exp desc; do
  [ -z "$exp" ] && continue
  echo "== $exp"
  WAIT_FOR_LOCK=1 .venv/bin/python evaluate.py "$desc" --exp "$exp" --parent e043 2>&1 | grep -E "CV AUC|vs e0|Error|error" 
done
