#!/bin/bash
# prints job status/stage changes until terminal.   scripts/watch_job.sh <job_id>
last=""
while true; do
  j=$(curl -s http://127.0.0.1:8100/jobs/$1)
  s=$(python -c "import json,sys; d=json.loads(sys.argv[1]); print(d['status'], d['current_stage'], 'attempt', d['attempts'], (d.get('error') or '')[:300])" "$j" 2>/dev/null)
  [ "$s" != "$last" ] && echo "$(date +%H:%M:%S) $s" && last="$s"
  case "$s" in succeeded*|failed*|cancelled*) break;; esac
  sleep 5
done
