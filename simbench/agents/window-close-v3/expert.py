"""Scripted expert for window-close-v3: get beside the handle bar, then push it toward the goal in -x."""
import numpy as np


class Expert:
    def __init__(self, gain=25.0, side=0.04, tol=0.03):
        self.gain, self.side, self.tol = gain, side, tol
        self.reset()

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand, handle, goal = obs[0:3], obs[4:7], obs[36:39]
        pre = handle + np.array([self.side, 0.0, 0.0])
        if self.phase == 0:
            target = pre
            if np.linalg.norm(hand - pre) < self.tol:
                self.phase = 1
        else:
            target = np.array([goal[0] - 0.08, handle[1], handle[2]])
            target[0] = min(target[0], handle[0] + self.side - 0.05)
        d = np.clip(self.gain * (target - hand), -1, 1)
        return np.array([d[0], d[1], d[2], 1.0])


def make(task):
    return Expert()
