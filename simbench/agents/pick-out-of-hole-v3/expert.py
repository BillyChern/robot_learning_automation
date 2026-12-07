"""Pick-out-of-hole expert: descend open over the puck, grasp, lift straight up out of the hole, carry to the goal."""
import numpy as np

Z_ABOVE = 0.12   # height to line up over the puck
Z_CLEAR = 0.07   # lift this far above the table before moving sideways


def _p(err, k=20.0):
    return np.clip(err * k, -1, 1)


class Expert:
    def __init__(self):
        self.reset()

    def reset(self):
        self.phase = 0
        self.n = 0

    def act(self, obs):
        h, grip, p, g = obs[0:3], obs[3], obs[4:7], obs[36:39]
        f = -1.0
        if self.phase == 0:
            tgt = np.r_[p[:2], p[2] + min(1.5 * np.linalg.norm(h[:2] - p[:2]), Z_ABOVE)]
            if np.linalg.norm(h[:2] - p[:2]) < 0.01 and h[2] < p[2] + 0.03:
                self.phase, self.n = 1, 0
        if self.phase == 1:
            tgt, f = np.r_[p[:2], p[2]], 1.0
            self.n += 1
            if self.n > 3:
                self.phase = 2
        if self.phase == 2:
            f = 1.0
            if np.linalg.norm(h - p) > 0.04:
                self.phase = 0
                tgt, f = np.r_[h[:2], Z_ABOVE], -1.0
            elif p[2] < Z_CLEAR:
                tgt = np.r_[h[:2], g[2] + 0.02]
            else:
                tgt = g + (h - p)
        return np.r_[_p(tgt - h), f]


def make(task):
    return Expert()
