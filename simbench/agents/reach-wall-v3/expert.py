"""Reach-wall expert: rise over the wall, then move the fingertip center to the goal."""
import numpy as np

TCP_OFF = np.array([0.0, 0.0, 0.045])  # hand minus fingertip center
SAFE_Z = 0.21                          # hand height that clears the wall top


class Expert:
    def reset(self):
        pass

    def act(self, obs):
        hand, goal = obs[:3], obs[36:39]
        tgt = goal + TCP_OFF
        if hand[1] < 0.78 and abs(hand[1] - tgt[1]) > 0.02:
            tgt = np.array([tgt[0], tgt[1], max(tgt[2], SAFE_Z)])
        d = np.clip(25.0 * (tgt - hand), -1, 1)
        return np.array([*d, -1.0])


def make(task):
    return Expert()
