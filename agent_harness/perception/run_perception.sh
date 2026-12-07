#!/bin/bash
# Start/stop both perception processes on the HP workstation.
#   run_perception.sh start|stop|status
# main (Molmo2 + proxy) :18800  agent-perception-venv     (transformers 4.57.1)
# sam3 worker           :18801  agent-perception-sam3-venv (transformers 5.x)
# Env overrides: PERCEPTION_DTYPE (Molmo2, default bfloat16), SAM3_DTYPE (default float16).
HERE="$(cd "$(dirname "$0")" && pwd)"
RUN=/home/yxy/data/projects/chem-llm-agent/run
VENV=/home/yxy/data/tools
mkdir -p "$RUN"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
case "$1" in
  start)
    for p in sam3 main; do
      if [ -f "$RUN/$p.pid" ] && kill -0 "$(cat $RUN/$p.pid)" 2>/dev/null; then echo "$p already running"; exit 1; fi
    done
    nohup $VENV/agent-perception-sam3-venv/bin/python "$HERE/service.py" --role sam3 > "$RUN/sam3.log" 2>&1 < /dev/null &
    echo $! > "$RUN/sam3.pid"
    nohup $VENV/agent-perception-venv/bin/python "$HERE/service.py" --role main > "$RUN/main.log" 2>&1 < /dev/null &
    echo $! > "$RUN/main.pid"
    echo "started sam3=$(cat $RUN/sam3.pid) main=$(cat $RUN/main.pid); logs in $RUN; wait ~30 s then: curl -s http://127.0.0.1:18800/health" ;;
  stop)
    for p in main sam3; do
      [ -f "$RUN/$p.pid" ] && kill "$(cat $RUN/$p.pid)" 2>/dev/null && echo "stopped $p"; rm -f "$RUN/$p.pid"
    done ;;
  status)
    for p in main sam3; do
      if [ -f "$RUN/$p.pid" ] && kill -0 "$(cat $RUN/$p.pid)" 2>/dev/null; then echo "$p running pid $(cat $RUN/$p.pid)"; else echo "$p stopped"; fi
    done
    curl -s -m 5 http://127.0.0.1:18800/health || echo "(no health)" ;;
  *) echo "usage: $0 start|stop|status"; exit 2 ;;
esac
