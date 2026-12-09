#!/bin/bash
# usage: run_meta3.sh MODEL SUFFIX [--hints hints.json]; three helpers take later quarters of the task list in parallel
cd /data/sonic/simbench/meta
m=$1; suf=$2; shift 2
root=/data/sonic/simbench/agents_open/$(echo $m | tr ':' '_')$([ "$1" = "--hints" ] && echo _hint)
for d in $root/*/; do [ -f "$d/result.json" ] || rm -rf "$d"; done 2>/dev/null
run() { PYTHONPATH=/data/sonic/simbench/bench /data/sonic/simbench/venv_agent/bin/python meta.py --model $m "$@" 2>&1 | grep --line-buffered -E "ACCEPTED|escalate"; }
for q in q2 q3 q4; do run "$@" --tasks $(cat $q.txt) > /dev/null & done
run "$@" >> run2_$(echo $m | tr ':' '_')$suf.log
wait
run "$@" > /dev/null   # pick up any task left by a worker that stopped early
echo DONE >> run3_$(echo $m | tr ':' '_')$suf.done
