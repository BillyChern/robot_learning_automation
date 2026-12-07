"""Push-back expert: grasp the block from above and drag it along the table to the goal."""
import numpy as np

TCP_OFF = np.array([0.0, 0.0, 0.045])  # hand minus fingertip center


class Expert:
    def reset(self):
        self.phase, self.n = "reach", 0

    def act(self, obs):
        hand, grip, obj, goal = obs[:3], obs[3], obs[4:7], obs[36:39]
        tcp = hand - TCP_OFF
        close = -1.0
        if self.phase == "reach":
            err = np.linalg.norm(tcp[:2] - obj[:2])
            tgt = obj + TCP_OFF + [0, 0, min(0.08, 2.0 * err) - 0.005]
            if err < 0.012 and tcp[2] - obj[2] < 0.01:
                self.phase, self.n = "grasp", 0
        if self.phase == "grasp":
            tgt, close = obj + TCP_OFF - [0, 0, 0.005], 1.0
            self.n += 1
            if self.n > 5:
                self.phase = "carry"
        if self.phase == "carry":
            close = 1.0
            tgt = goal + TCP_OFF + [0, 0, 0.005]
            if np.linalg.norm(tcp - obj) > 0.04:
                self.phase = "reach"
        d = np.clip(25.0 * (tgt - hand), -1, 1)
        return np.array([*d, close])


def make(task):
    return Expert()
