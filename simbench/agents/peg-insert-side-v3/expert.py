"""Scripted expert for peg-insert-side-v3: grasp the peg, lift, align its head with the hole, push in."""
import numpy as np
from scipy.spatial.transform import Rotation

HEAD = np.array([-0.13, 0.0, -0.01])  # peg head relative to the grasp point, in the peg frame


class Expert:
    def __init__(self):
        self.reset()

    def reset(self):
        self.phase, self.n = 0, 0

    def act(self, obs):
        hand, opening, grasp, quat, goal = obs[0:3], obs[3], obs[4:7], obs[7:11], obs[36:39]
        head = grasp + Rotation.from_quat(quat).apply(HEAD)
        grip = -1.0
        if self.phase == 0:  # hover above the peg
            exy = np.linalg.norm(hand[:2] - grasp[:2])
            tgt = np.r_[grasp[:2], grasp[2] + 0.01 + min(0.15, 1.5 * exy)]
            if exy < 0.01:
                self.phase = 1
        if self.phase == 1:  # descend around the peg
            tgt = np.r_[grasp[:2], grasp[2] + 0.01]
            if hand[2] < grasp[2] + 0.025:
                self.phase, self.n = 2, 0
        if self.phase == 2:  # close
            tgt, grip = hand.copy(), 1.0
            self.n += 1
            if self.n > 12 or (self.n > 3 and opening < 0.4):
                self.phase = 3
        if self.phase >= 3:
            grip = 1.0
            if np.linalg.norm(hand - grasp - np.r_[0, 0, 0.021]) > 0.04:  # dropped: start over
                self.phase, grip, tgt = 0, -1.0, hand + np.r_[0, 0, 0.05]
        if self.phase == 3:  # lift clear of the table
            tgt = hand + np.r_[0, 0, goal[2] - head[2]]
            if head[2] > 0.07:
                self.phase = 4
        if self.phase == 4:  # line up the head in front of the hole
            pre = goal + np.r_[0.12, 0, 0]
            tgt = hand + (pre - head)
            if np.linalg.norm((pre - head)[1:]) < 0.008 and abs(pre[0] - head[0]) < 0.03:
                self.phase = 5
        if self.phase == 5:  # push in along -x, holding y and z
            ins = goal + np.r_[-0.05, 0, 0]
            tgt = hand + (ins - head)
        d = np.clip(10.0 * (tgt - hand), -1, 1)
        return np.r_[d, grip]


def make(task):
    return Expert()
