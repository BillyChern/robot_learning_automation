"""Scripted expert for button-press-topdown-wall-v3: rise above the wall, hover over the button, press down."""
import numpy as np


class Expert:
    def reset(self):
        pass

    def act(self, obs):
        hand, btn = obs[0:3], obs[4:7]
        a = np.zeros(4)
        a[3] = 1.0
        xy_err = np.linalg.norm(btn[:2] - hand[:2])
        if xy_err > 0.02:
            target = np.array([btn[0], btn[1], max(btn[2] + 0.02, hand[2])])
            a[:3] = np.clip(25 * (target - hand), -1, 1)
        else:
            a[:2] = np.clip(15 * (btn[:2] - hand[:2]), -1, 1)
            a[2] = -1.0
        return a


def make(task):
    return Expert()
