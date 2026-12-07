"""Grasp the stick, thread its tip through the thermos handle, then drag the thermos to the goal."""
import numpy as np


def move(hand, target, gain=20.0):
    return np.clip((np.asarray(target) - hand) * gain, -1, 1)


def stick_axis(q):
    """World direction of the stick's long axis from an (x, y, z, w) quaternion."""
    x, y, z, w = q
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])


class Expert:
    hover = 0.08
    close_steps = 6
    grip_dx = -0.03
    depth = 0.04      # how far the tip goes past the handle

    def __init__(self):
        self.reset()

    def reset(self):
        self.stage = 0
        self.n = 0

    def act(self, obs):
        hand, stick, q, handle, goal = obs[0:3], obs[4:7], obs[7:11], obs[11:14], obs[36:39]
        tip = stick + 0.05 * stick_axis(q)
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
        off = hand - tip
        if self.stage == 2:  # bring the tip in front of the handle opening
            a[3] = 1
            t = np.array([handle[0] - 0.05, handle[1], handle[2]]) + off
            if stick[2] < 0.05:
                t[:2] = hand[:2]
            a[:3] = move(hand, t)
            if np.linalg.norm(tip - (t - off)) < 0.03:
                self.stage = 3
        if self.stage == 3:  # insert
            a[3] = 1
            t = np.array([handle[0] + self.depth, handle[1], handle[2]]) + off
            a[:3] = move(hand, t)
            if tip[0] > handle[0] + self.depth - 0.01:
                self.stage = 4
        if self.stage == 4:  # drag
            a[3] = 1
            t = hand + np.array([goal[0] - handle[0], goal[1] - handle[1], 0])
            t[2] = handle[2] + off[2]
            a[:3] = move(hand, t)
        return a


def make(task):
    return Expert()
