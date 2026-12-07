"""Scripted expert for door-unlock-v3: push the hanging lock lever's tip up and out to level."""
import numpy as np

FINGER = 0.045  # hand body sits this far above the fingertips


class Expert:
    def __init__(self, ahead=0.03, below=0.05, gain=20.0, tol=0.015):
        self.ahead, self.below, self.gain, self.tol = ahead, below, gain, tol
        self.reset()

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand, tip, goal = obs[0:3], obs[4:7], obs[36:39]
        hinge = goal + np.array([-0.1, 0.04, 0.0])
        y = hinge[1] - 0.05
        z = tip[2] - self.below + FINGER
        if self.phase == 0:  # move beside the lever (on the -x side), still in front of it
            clear = hand[0] < hinge[0] - 0.035
            tgt = np.array([hinge[0] - 0.05, y if clear else min(hand[1], y - 0.04), z])
            if clear and np.linalg.norm(hand[[0, 2]] - tgt[[0, 2]]) < self.tol:
                self.phase = 1
        if self.phase == 1:  # slide in so the rear finger lines up with the lever
            tgt = np.array([hinge[0] - 0.05, y, z])
            if abs(hand[1] - y) < 0.01:
                self.phase = 2
        if self.phase == 2:  # push the tip toward +x; it swings up as it goes
            tgt = np.array([tip[0] + self.ahead, y, z])
        d = np.clip(self.gain * (tgt - hand), -1, 1)
        return np.array([d[0], d[1], d[2], 1.0])


def make(task):
    return Expert()
