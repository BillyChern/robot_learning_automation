"""Scripted expert for box-close-v3: grasp the lid handle bar, lift just clear of the box rim, carry it onto the box."""
import numpy as np

GRASP_DZ = 0.11   # hand height above lid origin when the pads straddle the handle bar
CLEAR_Z = 0.10    # lid origin height that clears the box walls


class Expert:
    def reset(self):
        self.phase = 0
        self.t_close = 0

    def act(self, obs):
        hand, lid, goal = obs[0:3], obs[4:7], obs[36:39]
        grasp = lid + np.array([0, 0, GRASP_DZ])
        a = np.zeros(4)
        if self.phase == 0:  # approach handle with open fingers, staying above it until aligned
            a[3] = -1
            xy = np.linalg.norm(hand[:2] - grasp[:2])
            tgt = np.array([grasp[0], grasp[1], grasp[2] + min(0.05, 2 * xy)])
            if xy < 0.012 and abs(hand[2] - grasp[2]) < 0.01:
                self.phase = 1
        if self.phase == 1:  # close until the fingers stop moving
            tgt = grasp
            a[3] = 1
            self.t_close += 1
            if self.t_close > 4 and abs(obs[3] - obs[21]) < 0.01:
                self.phase = 2
        if self.phase == 2:  # lift until clear, then head straight for the goal
            a[3] = 1
            off = hand - lid
            tgt_lid = goal.copy() if lid[2] > CLEAR_Z else np.array([lid[0], lid[1], CLEAR_Z + 0.03])
            tgt = tgt_lid + off
        a[:3] = np.clip(20 * (tgt - hand), -1, 1)
        return a


def make(task):
    return Expert()
