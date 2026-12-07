"""Scripted expert for hammer-v3: grasp the handle, line the head up behind the nail, drive it in along +y."""
import numpy as np

HEAD = np.array([0.16, 0.072, 0.0])  # hammer origin -> centre of the +y striking face


class Expert:
    def __init__(self):
        self.reset()

    def reset(self):
        self.stage = 0
        self.n = 0

    def act(self, obs):
        hand, hm, nail = obs[0:3], obs[4:7], obs[11:14]
        grip = -1.0
        e = np.linalg.norm(hand[:2] - hm[:2])
        if self.stage == 0:  # come down over the handle
            target = np.array([hm[0], hm[1], 0.05 + min(0.1, 1.0 * e)])
            if e < 0.01 and hand[2] < 0.065:
                self.stage, self.n = 1, 0
        if self.stage == 1:  # close
            target, grip = np.array([hm[0], hm[1], 0.05]), 1.0
            self.n += 1
            if self.n > 5:
                self.stage = 2
        off = hand - hm
        if self.stage >= 2:
            grip = 1.0
            # where the hammer origin must be for the face to sit just behind the nail head
            line = nail - HEAD - np.array([0.0, 0.009, 0.0])
            if self.stage == 2:  # lift and bring the head in front of the nail
                tgt = line - np.array([0.0, 0.06, 0.0])
                if hm[2] < 0.05:
                    tgt[:2] = hm[:2]
                target = tgt + off
                if np.linalg.norm(hm - tgt) < 0.03:
                    self.stage = 3
            if self.stage == 3:  # strike along +y
                target = line + np.array([0.0, 0.12, 0.0]) + off
        d = target - hand - 2.0 * (hand - obs[18:21])
        a = np.clip(25 * d, -1, 1)
        return np.array([*a, grip])


def make(task):
    return Expert()
