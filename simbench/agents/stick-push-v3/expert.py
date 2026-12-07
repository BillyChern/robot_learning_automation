"""Grasp the stick, lift it, and push the thermos along +x to the goal with the stick tip."""
import numpy as np


def move(hand, target, gain=20.0):
    return np.clip((np.asarray(target) - hand) * gain, -1, 1)


class Expert:
    hover = 0.08
    close_steps = 6
    grip_dx = -0.02   # grasp point relative to stick center
    carry_z = 0.08

    def __init__(self):
        self.reset()

    def reset(self):
        self.stage = 0
        self.n = 0

    def act(self, obs):
        hand, stick, therm, goal = obs[0:3], obs[4:7], obs[11:14], obs[36:39]
        a = np.zeros(4)
        g = stick + np.array([self.grip_dx, 0, 0])
        xy_err = np.linalg.norm(hand[:2] - g[:2])
        if self.stage == 0:
            z = g[2] if xy_err < 0.02 else g[2] + self.hover
            a[:3] = move(hand, [g[0], g[1], z]); a[3] = -1
            if xy_err < 0.01 and hand[2] - g[2] < 0.03:
                self.stage = 1
        if self.stage == 1:
            a[:3] = move(hand, g); a[3] = 1
            self.n += 1
            if self.n > self.close_steps:
                self.stage = 2
        if self.stage == 2:  # lift, then line up behind the thermos
            a[3] = 1
            off = hand - stick
            t = np.array([therm[0] - 0.15, therm[1], self.carry_z]) + np.array([off[0], off[1], 0])
            if hand[2] < self.carry_z - 0.03:
                t[:2] = hand[:2]
            a[:3] = move(hand, t)
            if hand[2] > self.carry_z - 0.03:
                self.stage = 3
        if self.stage == 3:  # push
            a[3] = 1
            off = hand - stick
            t = np.array([goal[0] - 0.1, goal[1], self.carry_z]) + np.array([off[0], off[1], 0])
            a[:3] = move(hand, t)
        return a


def make(task):
    return Expert()
