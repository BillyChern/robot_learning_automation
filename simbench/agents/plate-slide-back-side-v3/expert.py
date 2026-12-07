"""Plate-slide-back-side expert: press down on the near part of the plate and drag it out by friction."""
import numpy as np

OFF = np.array([0.035, 0.0])   # contact point relative to plate center
Z_IN = 0.095                    # approach height (below the cabinet lip)
Z_PRESS = 0.0                   # commanded height while dragging (clipped by the arm)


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
        c = p[:2] + OFF
        if self.phase == 0:
            tgt = np.r_[c + u * 0.03, Z_IN]
            if np.linalg.norm(h - tgt) < 0.02:
                self.phase = 1
        if self.phase == 1:
            tgt = np.r_[c, Z_IN]
            if np.linalg.norm(h[:2] - c) < 0.012:
                self.phase = 2
        if self.phase == 2:
            tgt = np.r_[c, Z_PRESS]
            if h[2] < Z_IN - 0.008:
                self.phase = 3
        if self.phase == 3:
            if np.linalg.norm(h[:2] - c) > 0.04:
                self.phase = 0
                tgt = np.r_[h[:2], Z_IN]
            else:
                tgt = np.r_[c + u * 0.10, Z_PRESS]
        return np.r_[_p(tgt - h), 1.0]


def make(task):
    return Expert()
