"""Scripted expert for lever-pull-v3: come up under the lever ball with the top of the hand and push it up along its arc."""
import numpy as np


class Expert:
    push = 0.06
    c0 = np.array([0.0, 0.055, 0.07])
    c1 = np.array([0.0, 0.05, -0.04])

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand, ball, goal = obs[0:3], obs[4:7], obs[36:39]
        hinge = goal - [0, 0, 0.2]
        rel = ball - hinge
        phi = np.clip(np.arctan2(rel[2], -rel[1]), 0, np.pi / 2)
        t = np.array([0.0, np.sin(phi), np.cos(phi)])
        w = phi / (np.pi / 2)
        c = (1 - w) * self.c0 + w * self.c1
        if self.phase == 0:
            tgt = ball - self.c0 - [0, 0.03, 0.03]
            tgt[1] = max(tgt[1], 0.41)
            if np.linalg.norm(tgt - hand) < 0.03:
                self.phase = 1
        if self.phase == 1:
            tgt = ball - c - 0.03 * t
            if np.linalg.norm(tgt - hand) < 0.02:
                self.phase = 2
        if self.phase == 2:
            tgt = ball - c + self.push * t
        d = np.clip(25 * (tgt - hand), -1, 1)
        return np.array([d[0], d[1], d[2], 1.0])


def make(task):
    return Expert()
