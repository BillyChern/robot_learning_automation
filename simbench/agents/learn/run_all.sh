#!/bin/bash
# Usage: run_all.sh RUN [tasks...]; two tasks at a time, 5 workers each (12 processes total).
cd /data/sonic/simbench/agents/learn
RUN=$1; shift
TASKS=${@:-reach-v3 push-v3 pick-place-v3 door-open-v3 drawer-open-v3 drawer-close-v3 button-press-topdown-v3 peg-insert-side-v3 window-open-v3 window-close-v3}
mkdir -p runs/$RUN
printf "%s\n" $TASKS | xargs -P 2 -I{} sh -c "PYTHONPATH=/data/sonic/simbench/bench /data/sonic/simbench/venv_agent/bin/python learn.py --task {} --expert-dir ../{} --out runs/$RUN/{} --workers 5 > runs/$RUN/{}.out 2>&1"
touch runs/$RUN/DONE
