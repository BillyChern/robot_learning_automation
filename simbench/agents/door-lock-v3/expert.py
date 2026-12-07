"""Scripted expert for door-lock-v3: press the lock lever down round its hinge."""
import numpy as np

FINGER = 0.045  # hand body sits this far above the fingertips


class Expert:
    def __init__(self, r=0.075, lead=0.8, back=0.2, gain=30.0, tol=0.02):
        self.r, self.lead, self.back, self.gain, self.tol = r, lead, back, gain, tol
        self.reset()

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand, site, goal = obs[0:3], obs[4:7], obs[36:39]
        hinge = goal + np.array([0.0, 0.04, 0.1])
        dx, dz = site[0] - hinge[0], site[2] - hinge[2]
        th = np.arctan2(-dz, dx) - np.arctan2(-0.01, 0.09)  # lever angle, 0 = level
        y = hinge[1] - 0.05
        pt = lambda a, r: np.array([hinge[0] + r * np.cos(a), y, hinge[2] - r * np.sin(a) + FINGER])
        if self.phase == 0:  # hover above the lever
            tgt = pt(th - self.back, self.r) + np.array([0, 0, 0.02])
            if hand[2] < tgt[2] - 0.02:  # rise before moving over
                tgt = np.array([tgt[0], hand[1], tgt[2]])
            elif np.linalg.norm(hand - tgt) < self.tol:
                self.phase = 1
        if self.phase == 1:  # press it down along its arc
            tgt = pt(th + self.lead, self.r)
        d = np.clip((self.gain if self.phase else 12.0) * (tgt - hand), -1, 1)
        return np.array([d[0], d[1], d[2], 1.0])


def make(task):
    return Expert()
