import numpy as np

def make(task):
    class Controller:
        def __init__(self):
            self.goal = None

        def reset(self):
            self.goal = None
            return np.zeros(4)

        def act(self, obs):
            if self.goal is None:
                self.goal = obs[36:39]
            
            hand = obs[:3]
            goal = self.goal
            target = np.clip(10 * (goal - hand), -1, 1)
            return np.array([target[0], target[1], target[2], 0.0])

    return Controller()
