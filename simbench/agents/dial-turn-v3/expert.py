"""Scripted expert for dial-turn-v3: push the dial's top bar around its axis."""
import numpy as np


class Expert:
    def __init__(self, lead=0.7, radius=0.04, z=0.09, hover=0.11, tol=0.03, gain=25.0):
        self.lead, self.radius, self.z, self.hover, self.tol, self.gain = lead, radius, z, hover, tol, gain
        self.reset()

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand, pt, goal = obs[0:3], obs[4:7], obs[36:39]
        c = goal[:2] - np.array([0.0, 0.03])  # dial axis
        a = np.arctan2(pt[0] - c[0], -(pt[1] - c[1]))  # dial angle
        arc = lambda ang, r: c + r * np.array([np.sin(ang), -np.cos(ang)])
        if self.phase == 0:  # hover beside the bar, on the side we push from
            p = arc(a + 0.6, 0.07)
            tgt = np.array([p[0], p[1], self.hover])
            if np.linalg.norm(hand[:2] - p) < self.tol:
                self.phase = 1
        if self.phase == 1:  # descend so the fingertips sit between base and bar top
            p = arc(a + 0.6, 0.07)
            tgt = np.array([p[0], p[1], self.z])
            if hand[2] < self.z + 0.01:
                self.phase = 2
        if self.phase == 2:  # chase a point just ahead of the bar along its arc
            p = arc(a - self.lead, self.radius)
            tgt = np.array([p[0], p[1], self.z])
        d = np.clip(self.gain * (tgt - hand), -1, 1)
        return np.array([d[0], d[1], d[2], 1.0])


def make(task):
    return Expert()
