"""Scripted expert for reach-v3: proportional move of the gripper to the goal."""
import numpy as np


class Reach:
    """Closed-loop P controller on gripper-to-goal error."""

    def __init__(self, gain=10.0):
        self.gain = gain

    def reset(self):
        pass

    def act(self, obs):
        d = self.gain * (obs[36:39] - obs[0:3])
        return np.array([*np.clip(d, -1, 1), 0.0])


def make(task):
    return Reach()
