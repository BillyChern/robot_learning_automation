"""Scripted expert for button-press-wall-v3: rise over the wall, drop in front of the button, push along +y."""
import numpy as np

WALL_Y = 0.61      # back face of the wall
CLEAR_Z = 0.20     # height that clears the wall top (0.15) with the fingers


class Expert:
    def __init__(self, gain=25.0):
        self.gain = gain

    def reset(self):
        pass

    def act(self, obs):
        hand, btn, goal = obs[0:3], obs[4:7], obs[36:39]
        stand_y = (WALL_Y + btn[1]) / 2 + 0.005
        if hand[1] < WALL_Y + 0.01:
            # before the wall: go up and forward, aligned in x
            y = stand_y if hand[2] > CLEAR_Z - 0.02 else min(hand[1], WALL_Y - 0.04)
            target = np.array([btn[0], y, CLEAR_Z])
        elif abs(hand[2] - btn[2]) > 0.01 or abs(hand[0] - btn[0]) > 0.01:
            target = np.array([btn[0], stand_y, btn[2]])
        else:
            target = np.array([btn[0], goal[1] + 0.03, btn[2]])
        d = np.clip(self.gain * (target - hand), -1, 1)
        return np.array([d[0], d[1], d[2], 1.0])


def make(task):
    return Expert()
