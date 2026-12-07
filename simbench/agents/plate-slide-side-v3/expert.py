"""Plate-slide-side expert: lower the fingers behind the plate and push it along the line to the goal."""
import numpy as np

BACK = 0.075     # contact point distance behind the plate center
Z_HIGH = 0.10    # approach height
Z_PUSH = 0.05    # pushing height (fingertips near the table)


def _p(err, k=20.0):
    return np.clip(err * k, -1, 1)


class Expert:
    def __init__(self):
        self.reset()

    def reset(self):
        self.phase = 0

    def act(self, obs):
        h, p, g = obs[0:3], obs[4:7], obs[36:39]
        d = g[:2] - p[:2]
        u = d / max(np.linalg.norm(d), 1e-6)
        c = p[:2] - u * BACK
        if self.phase == 0:
            tgt = np.r_[c, Z_HIGH]
            if np.linalg.norm(h[:2] - c) < 0.02:
                self.phase = 1
        if self.phase == 1:
            tgt = np.r_[c, Z_PUSH]
            if h[2] < Z_PUSH + 0.015:
                self.phase = 2
        if self.phase == 2:
            if np.linalg.norm(h[:2] - c) > 0.04:
                self.phase = 0
                tgt = np.r_[h[:2], Z_HIGH]
            else:
                tgt = np.r_[c + u * 0.12, Z_PUSH]
        return np.r_[_p(tgt - h), 1.0]


def make(task):
    return Expert()
