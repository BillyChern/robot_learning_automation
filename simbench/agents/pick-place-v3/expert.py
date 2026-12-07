"""Scripted pick-and-place expert: reach above puck, descend, grasp, carry to goal, hold."""
import numpy as np


class Expert:
    def __init__(self, gain=10.0):
        self.gain = gain
        self.reset()

    def reset(self):
        self.phase = "reach"
        self.close_t = 0

    def move(self, hand, target, grip):
        d = np.clip(self.gain * (target - hand), -1, 1)
        return np.array([*d, grip], dtype=np.float32)

    def act(self, obs):
        hand, opening, puck, goal = obs[0:3], obs[3], obs[4:7], obs[36:39]
        dxy = np.linalg.norm(hand[:2] - puck[:2])
        if self.phase == "carry" and np.linalg.norm(hand - puck) > 0.04:
            self.phase, self.close_t = "reach", 0
        if self.phase == "reach":
            if dxy > 0.015:
                return self.move(hand, np.array([puck[0], puck[1], max(puck[2] + 0.08, hand[2] if dxy < 0.04 else 0)]), -1)
            target = np.array([puck[0], puck[1], puck[2] + 0.02])
            if hand[2] - puck[2] > 0.035 or dxy > 0.008:
                return self.move(hand, target, -1)
            self.phase = "grasp"
        if self.phase == "grasp":
            self.close_t += 1
            if self.close_t < 8:
                return np.array([0, 0, 0, 1], dtype=np.float32)
            self.phase = "carry"
        return self.move(hand, goal + (hand - puck), 1)


def make(task):
    return Expert()
