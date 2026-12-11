#!/usr/bin/env bash
# Run a command fully detached from the terminal session (survives restarts). Usage: fm27/run_detached.sh <name> <cmd...>
cd "$(dirname "$0")/.."
name=$1; shift
setsid nohup bash -c ". .venv/bin/activate && export HF_HUB_OFFLINE=1 && $*" > logs/$name.log 2>&1 < /dev/null &
echo "started $name pid $! -> logs/$name.log"
