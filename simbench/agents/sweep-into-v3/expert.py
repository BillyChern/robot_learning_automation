"""Sweep-into expert: get behind the block and push it straight into the hole."""
import numpy as np

TCP_OFF = np.array([0.0, 0.0, 0.045])  # hand minus fingertip center
KP = 20.0


class Expert:
    def reset(self):
        self.phase = "approach"

    def act(self, obs):
        hand, obj, goal = obs[:3], obs[4:7], obs[36:39]
        tcp = hand - TCP_OFF
        d = goal[:2] - obj[:2]
        d = d / (np.linalg.norm(d) + 1e-9)
        pre = obj[:2] - d * 0.045
        rel = tcp[:2] - obj[:2]
        lat = np.linalg.norm(rel - d * (rel @ d))
        if self.phase == "approach":
            e = np.linalg.norm(tcp[:2] - pre)
            z = obj[2] + (0.06 if e > 0.015 else -0.01)
            tgt = np.r_[pre, z]
            if e < 0.015 and tcp[2] < obj[2] + 0.005:
                self.phase = "push"
        if self.phase == "push":
            tgt = np.r_[obj[:2] + d * 0.05, obj[2] - 0.01]
            if lat > 0.025 or rel @ d > 0:
                self.phase = "approach"
        a = np.clip(KP * (tgt + TCP_OFF - hand), -1, 1)
        return np.r_[a, 1.0]


def make(task):
    return Expert()
