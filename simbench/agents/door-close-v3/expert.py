"""Scripted expert for door-close-v3: push the open door's front face round its hinge."""
import numpy as np


class Expert:
    def __init__(self, r=0.12, lead=0.5, z=0.15, gain=20.0):
        self.r, self.lead, self.z, self.gain = r, lead, z, gain
        self.reset()

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand, handle, goal = obs[0:3], obs[4:7], obs[36:39]
        hinge = goal[:2] + np.array([-0.385, 0.1])
        v, g = handle[:2] - hinge, goal[:2] - hinge
        phi = np.arctan2(v[1], v[0]) - np.arctan2(g[1], g[0])  # door angle, 0 = closed
        along = lambda a: np.array([np.cos(a), np.sin(a)])
        front = lambda a: np.array([np.sin(a), -np.cos(a)])
        if self.phase == 0:  # line up in front of the panel, between hinge and handle
            p = hinge + self.r * along(phi) + 0.06 * front(phi)
            if np.linalg.norm(hand[:2] - p) < 0.02 and abs(hand[2] - self.z) < 0.03:
                self.phase = 1
        if self.phase == 1:  # chase a point on the panel slightly ahead of it
            p = hinge + self.r * along(phi + self.lead)
        tgt = np.array([p[0], p[1], self.z])
        d = np.clip(self.gain * (tgt - hand), -1, 1)
        return np.array([d[0], d[1], d[2], 1.0])


def make(task):
    return Expert()
