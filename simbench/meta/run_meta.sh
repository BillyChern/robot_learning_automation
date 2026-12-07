#!/bin/bash
cd /data/sonic/simbench/meta
for m in qwen2.5-coder:14b qwen2.5-coder:7b; do
  PYTHONPATH=/data/sonic/simbench/bench /data/sonic/simbench/venv_agent/bin/python meta.py --model $m "$@" 2>&1 | grep --line-buffered -E "ACCEPTED|escalate" >> run_meta_$(echo $m | tr ':' '_').log
done
echo METADONE >> run_meta.done
