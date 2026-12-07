"""Scripted expert for handle-press-side-v3: hover over the handle tip, then press it down."""
import numpy as np


class Expert:
    def reset(self):
        self.stage = 0

    def __init__(self):
        self.reset()

    def act(self, obs):
        hand, h, goal = obs[0:3], obs[4:7], obs[36:39]
        if self.stage == 0:
            target = np.array([h[0], h[1], h[2] + 0.04])
            if np.linalg.norm(hand[:2] - h[:2]) < 0.03:
                self.stage = 1
        else:
            target = np.array([h[0], h[1], goal[2] - 0.05])
        d = np.clip(25 * (target - hand - 2.0 * (hand - obs[18:21])), -1, 1)
        return np.array([*d, -1.0])


def make(task):
    return Expert()
