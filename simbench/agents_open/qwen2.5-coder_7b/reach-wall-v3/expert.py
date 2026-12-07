import numpy as np

def make(task):
    class Controller:
        def __init__(self):
            self.goal = None
            self.last_obs = None

        def reset(self):
            self.goal = None
            self.last_obs = None

        def act(self, obs):
            if self.last_obs is None:
                self.last_obs = obs
                self.goal = obs[36:39]
                return np.array([0.0, 0.0, 0.0, 0.0])

            hand = obs[:3]
            goal = self.goal
            dx = np.clip(10.0 * (goal[0] - hand[0]), -1, 1)
            dy = np.clip(10.0 * (goal[1] - hand[1]), -1, 1)
            dz = np.clip(10.0 * (goal[2] - hand[2]), -1, 1)
            effort = 0.0

            self.last_obs = obs
            return np.array([dx, dy, dz, effort])

    return Controller()
