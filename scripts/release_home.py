"""Robot program: open the gripper, rise straight up 10 cm, move to the Kinova Home pose (run via scripts/run_release_home.py)."""
import numpy as np

from rlpj.robot.session import RobotSession

HOME = np.array([0.0, 15.0, 230.0, 0.0, 55.0, 90.0])

with RobotSession(program="release_home") as s:
    s.phase("release")
    s.gripper(0.0, "open: let go of the drawer")
    s.phase("rise")
    T = s.kin.fk(np.asarray(s.feedback()["q"], float))
    T[2, 3] += 0.10
    s.move_line("rise", T, "slow")
    s.phase("home")
    try:
        s.move_joint("to_home", HOME, "slow")
    except Exception as e:                       # a wide joint sweep can leave the cell: straight tool line first
        s.decide(f"joint move refused ({str(e)[30:90]}); straight line to the Home tool pose, then the joints")
        s.move_line("line_to_home", s.kin.fk(HOME), "slow")
        s.move_joint("to_home", HOME, "slow")
    # the session returns to its start joints at the end; here the start was over the drawer, so make Home the return pose
    s.q_home = HOME.copy()
    if s.wd is not None:
        s.wd.stdin.write(("HOME " + " ".join(f"{v:.4f}" for v in s.q_home) + "\n").encode()); s.wd.stdin.flush()
    s.claim("success")
