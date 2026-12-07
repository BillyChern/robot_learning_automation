"""Scripted expert for coffee-pull-v3: grasp the mug from above and carry it away from the machine to the goal."""
import numpy as np

GRASP_Z = 0.05     # hand height that puts the finger pads around the mug body
CARRY_Z = 0.07
SAFE_Z = 0.13


class Expert:
    def __init__(self, gain=25.0):
        self.gain = gain
        self.reset()

    def reset(self):
        self.phase, self.n = "approach", 0

    def act(self, obs):
        hand, mug, goal = obs[0:3], obs[4:7], obs[36:39]
        xy_err = np.linalg.norm(hand[:2] - mug[:2])
        grip = -1.0
        if self.phase == "approach":
            z = SAFE_Z if xy_err > 0.012 else GRASP_Z
            target = np.array([mug[0], mug[1], z])
            if xy_err < 0.012 and hand[2] < GRASP_Z + 0.01:
                self.phase = "close"
        if self.phase == "close":
            target, grip = np.array([mug[0], mug[1], GRASP_Z]), 1.0
            self.n += 1
            if self.n > 3 and (obs[21] - obs[3] < 0.01 or obs[3] < 0.5):
                self.phase = "carry"
        if self.phase == "carry":
            target, grip = np.array([goal[0], goal[1], CARRY_Z]), 1.0
            if xy_err > 0.04:  # lost the mug: go again
                self.reset()
        d = np.clip(self.gain * (target - hand), -1, 1)
        return np.array([d[0], d[1], d[2], grip])


def make(task):
    return Expert()
