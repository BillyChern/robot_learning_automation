"""Scripted expert for faucet-close-v3: get behind the handle, then sweep it around the faucet axis."""
import numpy as np

SIGN = -1  # +1 opens (counter-clockwise from above), -1 closes
L = 0.175


class Expert:
    def __init__(self, sign=SIGN):
        self.s = sign
        self.reset()

    def reset(self):
        self.stage = 0

    def act(self, obs):
        hand, h, goal = obs[0:3], obs[4:7], obs[36:39]
        c = goal[:2] - np.array([self.s * L, 0.0])           # faucet axis
        rel = h[:2] - c
        th = np.arctan2(rel[1], rel[0]) - np.arctan2(-L, -self.s * 0.015)
        d = np.array([np.sin(th), -np.cos(th)])                # handle direction
        t = self.s * np.array([-d[1], d[0]])                   # push direction
        r, zh = 0.14, h[2] + 0.01
        if self.stage == 0:
            p = c + r * d - 0.05 * t
            target = np.array([p[0], p[1], zh])
            if np.linalg.norm(hand - target) < 0.02:
                self.stage = 1
        if self.stage == 1:
            p = c + r * d + 0.08 * t
            target = np.array([p[0], p[1], zh])
        a = np.clip(30 * (target - hand), -1, 1)
        return np.array([*a, -1.0])


def make(task):
    return Expert()
