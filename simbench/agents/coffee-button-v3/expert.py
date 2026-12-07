"""Scripted expert for coffee-button-v3: line up with the machine's button, then push it in along +y."""
import numpy as np


class Expert:
    def __init__(self, gain=25.0):
        self.gain = gain

    def reset(self):
        pass

    def act(self, obs):
        hand, btn, goal = obs[0:3], obs[4:7], obs[36:39]
        lateral = np.abs(hand[[0, 2]] - btn[[0, 2]]).max()
        if lateral > 0.01 and hand[1] < btn[1] - 0.03:
            target = np.array([btn[0], min(hand[1] + 0.05, btn[1] - 0.04), btn[2]])
        else:
            target = np.array([btn[0], goal[1] + 0.03, btn[2]])
        d = np.clip(self.gain * (target - hand), -1, 1)
        return np.array([d[0], d[1], d[2], 1.0])


def make(task):
    return Expert()
