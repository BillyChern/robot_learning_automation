"""Scripted expert for handle-pull-side-v3: grasp the lever arm from above (fingers straddle it), then lift slowly."""
import numpy as np


class Expert:
    lift = 0.3
    dx = -0.01

    def reset(self):
        self.phase, self.n = 0, 0

    def act(self, obs):
        hand, obj = obs[0:3], obs[4:7]
        grasp = obj + [self.dx, 0, 0]
        g = -1.0
        if self.phase == 0:
            xy = np.linalg.norm(hand[:2] - grasp[:2])
            tgt = grasp + [0, 0, 0.07]
            tgt[2] = max(tgt[2], min(hand[2], tgt[2] + 4 * xy))
            if xy < 0.012:
                self.phase = 1
        if self.phase == 1:
            tgt = grasp + [0, 0, 0.02]
            if hand[2] < tgt[2] + 0.008:
                self.phase, self.n = 2, 0
        if self.phase == 2:
            tgt, g = hand.copy(), 1.0
            self.n += 1
            if self.n >= 6:
                self.phase = 3
        if self.phase == 3:
            g = 1.0
            if hand[2] - obj[2] > 0.06:
                self.phase = 0
            d = np.clip(25 * (grasp - hand), -1, 1)
            return np.array([d[0], d[1], self.lift, g])
        d = np.clip(25 * (tgt - hand), -1, 1)
        return np.array([d[0], d[1], d[2], g])


def make(task):
    return Expert()
