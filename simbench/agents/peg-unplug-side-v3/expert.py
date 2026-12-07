"""Grasp the plug from above and pull it sideways (+x) to the goal."""
import numpy as np


def move(hand, target, gain=20.0):
    return np.clip((np.asarray(target) - hand) * gain, -1, 1)


class Expert:
    close_steps = 6
    dz = 0.0
    dx = 0.0
    hover = 0.1

    def __init__(self):
        self.reset()

    def reset(self):
        self.stage = 0
        self.n = 0

    def act(self, obs):
        hand, peg, goal = obs[0:3], obs[4:7], obs[36:39]
        a = np.zeros(4)
        tgt = peg + np.array([self.dx, 0, self.dz])
        xy_err = np.linalg.norm(hand[:2] - tgt[:2])
        if self.stage == 0:
            z = tgt[2] if xy_err < 0.02 else tgt[2] + self.hover
            if xy_err > 0.02 and hand[2] < tgt[2] + self.hover - 0.02:
                a[:3] = move(hand, [hand[0], hand[1], z]); a[3] = -1; return a
            a[:3] = move(hand, [tgt[0], tgt[1], z])
            a[3] = -1
            if xy_err < 0.01 and abs(hand[2] - tgt[2]) < 0.01:
                self.stage = 1
        if self.stage == 1:
            a[:3] = move(hand, tgt)
            a[3] = 1
            self.n += 1
            if self.n > self.close_steps:
                self.stage = 2
        if self.stage == 2:
            a[3] = 1
            a[:3] = move(hand, hand + (goal - peg) + np.array([0.02, 0, 0]))
        return a


def make(task):
    return Expert()
