"""Scripted expert for pick-place-wall-v3: top-down grasp, lift above the wall, carry over it, lower to the goal."""
import numpy as np

SAFE_Z = 0.21          # hand height that clears the wall with the puck hanging below
WALL_Y = (0.74, 0.76)  # wall faces (y), it spans x -0.02..0.22 and z 0..0.12


class Expert:
    def reset(self):
        self.phase, self.n = 0, 0

    def act(self, obs):
        hand, puck, goal = obs[0:3], obs[4:7], obs[36:39]
        g = -1.0
        if self.phase == 0:      # above the puck, descending on the way
            tgt = puck + [0, 0, 0.03]
            xy = np.linalg.norm(hand[:2] - puck[:2])
            if xy > 0.012:
                tgt[2] = max(tgt[2], min(hand[2], puck[2] + 0.03 + 4 * xy))
            elif hand[2] < tgt[2] + 0.006:
                self.phase, self.n = 1, 0
        if self.phase == 1:      # close
            tgt, g = puck + [0, 0, 0.03], 1.0
            self.n += 1
            if self.n >= self.close_steps:
                self.phase = 2
        if self.phase == 2:      # carry: lift, cross the wall high, then go to the goal
            g = 1.0
            if puck[2] < 0.03 and hand[2] - puck[2] > 0.06:
                self.phase = 0
            tgt = goal + (hand - puck)
            if hand[1] < WALL_Y[1] + 0.04:
                tgt[2] = max(tgt[2], SAFE_Z)
                if hand[2] < SAFE_Z - 0.04:
                    tgt[1] = min(tgt[1], WALL_Y[0] - 0.05)
        d = np.clip(25 * (tgt - hand), -1, 1)
        return np.array([d[0], d[1], d[2], g])

    close_steps = 6


def make(task):
    return Expert()
