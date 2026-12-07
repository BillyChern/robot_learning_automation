"""Scripted expert for hand-insert-v3: grasp the block, carry it over the hole and lower it in."""
import numpy as np


class Expert:
    def __init__(self):
        self.reset()

    def reset(self):
        self.stage = 0
        self.n = 0

    def act(self, obs):
        hand, b, goal = obs[0:3], obs[4:7], obs[36:39]
        grip, k = -1.0, 25.0
        e = np.linalg.norm(hand[:2] - b[:2])
        if self.stage == 0:  # come down around the block, centred on it
            target = np.array([b[0], b[1], b[2] + 0.015 + min(0.05, 2 * e)])
            if e < 0.006 and hand[2] < b[2] + 0.028:
                self.stage, self.n = 1, 0
        if self.stage == 1:  # close
            target, grip = np.array([b[0], b[1], b[2] + 0.015]), 1.0
            self.n += 1
            if self.n > 6:
                self.stage = 2
        off = (hand - b) * [1, 1, 0]
        if self.stage >= 2 and (np.linalg.norm(off) > 0.03 or hand[2] - b[2] > 0.05) and b[2] > 0.04:
            self.stage, self.n = 4, 0          # lost the block: back off and regrasp
        if self.stage == 2:  # lift while carrying it over the hole
            grip, target = 1.0, np.array([goal[0], goal[1], 0.115]) + off
            if np.linalg.norm(b[:2] - goal[:2]) < 0.015:
                self.stage = 3
        if self.stage == 3:  # lower it in
            grip, target = 1.0, np.array([goal[0], goal[1], goal[2]]) + off
        if self.stage == 4:
            target = np.array([hand[0], hand[1], b[2] + 0.07])
            self.n += 1
            if self.n > 8:
                self.stage = 0
        a = np.clip(k * (target - hand - 2.0 * (hand - obs[18:21])), -1, 1)
        return np.array([*a, grip])


def make(task):
    return Expert()
