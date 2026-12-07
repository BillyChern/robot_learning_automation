"""Scripted door-open expert: hook behind the handle bar and swing it along the hinge arc."""
import numpy as np

HINGE_FROM_GOAL = np.array([0.115, 0.35])   # hinge xy relative to the goal site
HOOK = np.array([0.03, 0.045])              # hook point relative to handle, in the closed-door frame


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


class Expert:
    def __init__(self, lead=0.6, z_hook=0.14, z_safe=0.21, gain=20.0, near=0.03):
        self.lead, self.z_hook, self.z_safe, self.gain, self.near = lead, z_hook, z_safe, gain, near
        self.reset()

    def reset(self):
        self.phase = 0
        self.r0 = None

    def act(self, obs):
        hand, handle, goal = obs[0:3], obs[4:7], obs[36:39]
        hinge = goal[:2] + HINGE_FROM_GOAL
        rel = handle[:2] - hinge
        if self.r0 is None:
            self.r0 = rel.copy()
            self.ang0 = np.arctan2(rel[1], rel[0])
        theta = np.arctan2(rel[1], rel[0]) - self.ang0
        hook_rel = rot(theta) @ (self.r0 + HOOK)
        hook = hinge + hook_rel
        grip = 1.0
        if self.phase == 0:
            tgt = np.array([*hook, self.z_safe])
            if np.linalg.norm(hand[:2] - hook) < self.near:
                self.phase = 1
        elif self.phase == 1:
            tgt = np.array([*hook, self.z_hook])
            if hand[2] < self.z_hook + 0.01:
                self.phase = 2
        else:
            tgt = np.array([*(hinge + rot(theta - self.lead) @ (self.r0 + HOOK)), self.z_hook])
        d = np.clip(self.gain * (tgt - hand), -1, 1)
        return np.array([*d, grip])


def make(task):
    return Expert()
