"""Scripted drawer-close expert: back off in front of the handle, drop to its height, push along +y."""
import numpy as np


class Expert:
    def __init__(self, gain=15.0):
        self.gain = gain

    def reset(self):
        self.pushing = False

    def act(self, obs):
        hand, handle, goal = obs[0:3], obs[4:7], obs[36:39]
        if not hasattr(self, "pushing"):
            self.reset()
        if not self.pushing:
            clear = hand[1] < handle[1] - 0.035  # gripper is in front of the handle
            z = handle[2] if clear else max(hand[2], handle[2] + 0.06)
            target = np.array([handle[0], handle[1] - 0.05, z])
            if clear and abs(hand[2] - handle[2]) < 0.02 and abs(hand[0] - handle[0]) < 0.02:
                self.pushing = True
        if self.pushing:
            target = np.array([handle[0], goal[1] + 0.05, handle[2]])
        d = np.clip(self.gain * (target - hand), -1, 1)
        return np.array([d[0], d[1], d[2], 1.0])


def make(task):
    return Expert()
