"""Scripted expert for drawer-open-v3: approach above the handle, drop onto it, close and pull toward the goal."""
import numpy as np


class DrawerOpen:
    def __init__(self, gain=25.0):
        self.gain = gain
        self.reset()

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand, handle, goal = obs[0:3], obs[4:7], obs[36:39]
        grip = -1.0
        xy_err = np.linalg.norm((handle - hand)[:2])
        if self.phase == 0:
            tgt = np.array([handle[0], handle[1], handle[2] + 0.06])
            if xy_err < 0.015:
                self.phase = 1
        if self.phase == 1:
            tgt = handle.copy()
            if hand[2] - handle[2] < 0.012:
                self.phase = 2
        if self.phase == 2:
            tgt = np.array([goal[0], goal[1] - 0.05, handle[2] - 0.005])
            grip = 1.0
        d = np.clip(self.gain * (tgt - hand), -1, 1)
        return np.array([d[0], d[1], d[2], grip])


def make(task):
    return DrawerOpen()
