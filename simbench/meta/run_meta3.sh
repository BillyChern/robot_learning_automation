#!/bin/bash
# usage: run_meta3.sh MODEL SUFFIX [--hints hints.json]
cd /data/sonic/simbench/meta
m=$1; suf=$2; shift 2
PYTHONPATH=/data/sonic/simbench/bench /data/sonic/simbench/venv_agent/bin/python meta.py --model $m "$@" 2>&1 | grep --line-buffered -E "ACCEPTED|escalate" >> run2_$(echo $m | tr ':' '_')$suf.log
echo DONE >> run3_$(echo $m | tr ':' '_')$suf.done
