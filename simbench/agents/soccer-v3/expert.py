"""Grasp the ball, line it up with the goal mouth, carry it straight in."""
import numpy as np


def move(hand, target, gain=10.0):
    return np.clip((np.asarray(target) - hand) * gain, -1, 1)


class Expert:
    hover = 0.08
    close_steps = 6
    tol = 0.01
    stop = 0.10

    def __init__(self):
        self.reset()

    def reset(self):
        self.stage = 0
        self.n = 0

    def act(self, obs):
        hand, ball, goal = obs[0:3], obs[4:7], obs[36:39]
        a = np.zeros(4)
        xy_err = np.linalg.norm(hand[:2] - ball[:2])
        if self.stage == 0:
            z = ball[2] if xy_err < 0.02 else ball[2] + self.hover
            if xy_err > 0.02 and hand[2] < ball[2] + self.hover - 0.02 and xy_err < 0.06:
                a[:3] = move(hand, [hand[0], hand[1], z]); a[3] = -1; return a
            a[:3] = move(hand, [ball[0], ball[1], z]); a[3] = -1
            if xy_err < 0.01 and hand[2] - ball[2] < 0.025:
                self.stage = 1
        if self.stage == 1:
            a[:3] = move(hand, ball); a[3] = 1
            self.n += 1
            if self.n > self.close_steps:
                self.stage = 2
        if self.stage == 2:
            a[3] = 1
            off = hand[:2] - ball[:2]
            ty = goal[1] if abs(ball[0] - goal[0]) < self.tol else goal[1] - self.stop
            t = np.array([goal[0], ty]) + off
            a[:3] = move(hand, [t[0], t[1], 0.06])
        return a


def make(task):
    return Expert()
