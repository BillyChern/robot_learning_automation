#!/bin/bash
# Demonstration-count sweep with the learn agent's unchanged script (all 50 tasks; 10 and 100 already exist).
cd /data/sonic/simbench/agents/learn
ALL=$(cd .. && ls -d *-v3)
P="PYTHONPATH=/data/sonic/simbench/bench /data/sonic/simbench/venv_agent/bin/python learn.py"
for n in 5 25 50; do mkdir -p runs/d$n
  for t in $ALL; do [ -f runs/d$n/$t/result.json ] || echo $t; done | xargs -P 3 -I{} sh -c "$P --task {} --expert-dir ../{} --out runs/d$n/{} --workers 5 --demos $n > runs/d$n/{}.out 2>&1"
  for t in $ALL; do LEARN_RUN=d$n CUDA_VISIBLE_DEVICES= PYTHONPATH=/data/sonic/simbench/ref ../../venv_ref/bin/python ../../ref/score.py policy:make $t 2>/dev/null | tail -1; done > /data/sonic/simbench/ref/il_d${n}_scores.jsonl
done
echo SWEEPDONE
