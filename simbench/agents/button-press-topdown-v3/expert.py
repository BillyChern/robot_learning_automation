"""Scripted expert for button-press-topdown-v3: hover above the button, then push straight down."""
import numpy as np


class Expert:
    def __init__(self, gain=25.0, hover=0.03, tol=0.015):
        self.gain, self.hover, self.tol = gain, hover, tol

    def reset(self):
        pass

    def act(self, obs):
        hand, btn, goal = obs[0:3], obs[4:7], obs[36:39]
        err_xy = btn[:2] - hand[:2]
        if np.linalg.norm(err_xy) > self.tol:
            tz = btn[2] + self.hover
            # Do not move far in xy until high enough to clear the button housing.
            if hand[2] < btn[2] and np.linalg.norm(err_xy) < 0.12:
                err_xy = err_xy * 0.0
        else:
            tz = goal[2] - 0.05
        d = np.array([err_xy[0], err_xy[1], tz - hand[2]]) * self.gain
        return np.append(np.clip(d, -1, 1), 1.0)


def make(task):
    return Expert()
