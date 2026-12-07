"""Scripted expert for handle-press-v3: move over the handle, then press it straight down."""
import numpy as np


class Expert:
    def reset(self):
        pass

    def act(self, obs):
        hand, handle, goal = obs[0:3], obs[4:7], obs[36:39]
        xy_err = np.linalg.norm(hand[:2] - handle[:2])
        z = goal[2] - 0.05 if xy_err < 0.02 else max(handle[2] + 0.02, hand[2])
        d = np.clip(25 * (np.array([handle[0], handle[1], z]) - hand), -1, 1)
        return np.array([d[0], d[1], d[2], 1.0])


def make(task):
    return Expert()
