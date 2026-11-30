"""Run scripts/release_home.py through run_attempt (recorded, model-checked). --dry plans without moving."""
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlpj.orchestrator.attempts import run_attempt  # noqa: E402

dry = "--dry" in sys.argv
work = ROOT / "runs/drawers_setup/home"
work.mkdir(parents=True, exist_ok=True)
shutil.copy(ROOT / "scripts/release_home.py", work / "release_home.py")
r = run_attempt(str(work), "python release_home.py", str(work / time.strftime("release_%Y%m%d_%H%M%S")), not dry,
                extra_env={"RLPJ_TASK": "drawer_lying"}, timeout_s=600)
print("release_home:", r.exit_code, r.outcome)
