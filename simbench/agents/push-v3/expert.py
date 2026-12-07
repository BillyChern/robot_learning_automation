"""Scripted expert for push-v3: grasp the puck low and slide it to the goal."""
import numpy as np


class Expert:
    def __init__(self, gain=12.0):
        self.gain = gain
        self.reset()

    def reset(self):
        self.closing = 0

    def move(self, hand, target, grip):
        d = np.clip(self.gain * (target - hand), -1, 1)
        return np.array([*d, grip])

    def act(self, obs):
        hand, puck, goal = obs[0:3], obs[4:7], obs[36:39]
        dxy = np.linalg.norm(hand[:2] - puck[:2])
        if self.closing == 0:
            if dxy > 0.015:
                z = puck[2] + (0.05 if dxy > 0.04 else 0.03)
                return self.move(hand, np.array([puck[0], puck[1], z]), -1)
            if hand[2] - puck[2] > 0.03:
                return self.move(hand, np.array([puck[0], puck[1], puck[2]]), -1)
            self.closing = 1
        if self.closing < 6:
            self.closing += 1
            return np.array([0, 0, 0, 1.0])
        if dxy > 0.03:
            self.closing = 0
            return self.move(hand, np.array([hand[0], hand[1], 0.12]), -1)
        target = np.array([goal[0], goal[1], goal[2] + 0.01])
        return self.move(hand, hand + (target - puck), 1)


def make(task):
    return Expert()
