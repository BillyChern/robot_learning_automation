"""Shelf-place expert: grasp the block, lift it to shelf height in front of the shelf, then slide it in."""
import numpy as np

TCP_OFF = np.array([0.0, 0.0, 0.045])  # hand minus fingertip center
KP, KD = 20.0, 1.5


class Expert:
    def reset(self):
        self.phase, self.n, self.hold = "reach", 0, None

    def act(self, obs):
        hand, obj, goal = obs[:3], obs[4:7], obs[36:39]
        vel = hand - obs[18:21]
        tcp = hand - TCP_OFF
        close = -1.0
        if self.phase == "reach":
            err = np.linalg.norm(tcp[:2] - obj[:2])
            tgt = obj + TCP_OFF + [0, 0, min(0.08, 3.0 * max(err - 0.005, 0)) - 0.005]
            if err < 0.008 and tcp[2] - obj[2] < 0.008 and np.linalg.norm(vel) < 0.004:
                self.phase, self.n, self.hold = "grasp", 0, hand.copy()
        if self.phase == "grasp":
            tgt, close = self.hold, 1.0
            self.n += 1
            if (self.n > 8 and abs(obs[3] - obs[21]) < 0.005) or self.n > 25:
                self.phase = "carry"
        if self.phase == "carry":
            close = 1.0
            tgt = goal + TCP_OFF
            if obj[2] < goal[2] - 0.03:          # lift first, staying in front of the shelf
                tgt = np.array([goal[0], min(tcp[1], goal[1] - 0.15), goal[2]]) + TCP_OFF
            if np.linalg.norm(tcp - obj) > 0.04:
                self.phase = "reach"
        d = np.clip(KP * (tgt - hand) - KD * vel / 0.01 * 0.1, -1, 1)
        return np.array([*d, close])


def make(task):
    return Expert()
