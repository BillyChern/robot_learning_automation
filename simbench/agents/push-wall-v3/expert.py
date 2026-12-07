"""Pick the puck, lift it over the wall, set it down on the goal."""
import numpy as np


def move(hand, target, gain=20.0):
    return np.clip((np.asarray(target) - hand) * gain, -1, 1)


class Expert:
    def __init__(self):
        self.reset()

    def reset(self):
        self.stage = 0
        self.n = 0

    def act(self, obs):
        hand, puck, goal = obs[0:3], obs[4:7], obs[36:39]
        a = np.zeros(4)
        xy_err = np.linalg.norm(hand[:2] - puck[:2])
        if self.stage == 0:  # approach above puck, descend once aligned
            z = puck[2] + 0.02 if xy_err < 0.02 else max(puck[2] + 0.06, hand[2] - 0.0)
            a[:3] = move(hand, [puck[0], puck[1], z])
            a[3] = -1
            if xy_err < 0.012 and hand[2] - puck[2] < 0.03:
                self.stage = 1
        if self.stage == 1:  # close
            a[:3] = move(hand, [puck[0], puck[1], puck[2]])
            a[3] = 1
            self.n += 1
            if self.n > self.close_steps:
                self.stage = 2
        if self.stage == 2:  # carry over the wall
            a[3] = 1
            past = puck[1] > 0.78
            z = goal[2] + 0.03 if past else 0.21
            ty = goal[1] if (puck[2] > 0.16 or past) else min(goal[1], 0.69)
            a[:3] = move(hand, [goal[0], ty, z])
        return a

    close_steps = 6


def make(task):
    return Expert()
