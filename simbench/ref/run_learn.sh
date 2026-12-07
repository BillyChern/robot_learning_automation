#!/bin/bash
# Run the learn agent's unchanged script: full budget on the 40 remaining tasks, then 10 demos on all 50 tasks.
cd /data/sonic/simbench/agents/learn
ALL=$(cd .. && ls -d *-v3)
P="PYTHONPATH=/data/sonic/simbench/bench /data/sonic/simbench/venv_agent/bin/python learn.py"
for t in $ALL; do [ -f runs/agent/$t/result.json ] || echo $t; done | xargs -P 3 -I{} sh -c "$P --task {} --expert-dir ../{} --out runs/agent/{} --workers 5 > runs/agent/{}.out 2>&1"
mkdir -p runs/d10
for t in $ALL; do [ -f runs/d10/$t/result.json ] || echo $t; done | xargs -P 3 -I{} sh -c "$P --task {} --expert-dir ../{} --out runs/d10/{} --workers 5 --demos 10 > runs/d10/{}.out 2>&1"
echo ALLDONE
