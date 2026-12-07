"""Scripted expert for window-open-v3: reach left of the handle, then push it +x."""
import numpy as np


class Expert:
    def __init__(self, task):
        self.task = task
        self.reset()

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand, h, goal = obs[0:3], obs[4:7], obs[36:39]
        a = np.zeros(4)
        a[3] = 1.0
        if self.phase == 0:
            tgt = np.array([h[0] - 0.015, h[1], h[2]])
            if np.linalg.norm(tgt - hand) < 0.03:
                self.phase = 1
        if self.phase == 1:
            tgt = np.array([goal[0] + 0.05, h[1], h[2]])
        a[:3] = np.clip(25 * (tgt - hand), -1, 1)
        return a


def make(task):
    return Expert(task)
