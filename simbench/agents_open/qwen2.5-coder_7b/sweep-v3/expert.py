import numpy as np

class SweepController:
    def __init__(self):
        self.target = None
        self.grasp_threshold = 0.01
        self.move_threshold = 0.01
        self.grasp_effort = 0.5
        self.move_effort = 0.1

    def reset(self, obs):
        self.target = np.array(obs[36:39])
        return np.array([0, 0, 0, 0])

    def act(self, obs):
        hand = np.array(obs[:3])
        object1 = np.array(obs[4:7])
        goal = self.target

        if np.linalg.norm(object1 - hand) < self.grasp_threshold:
            return np.array([0, 0, 0, self.grasp_effort])

        if np.linalg.norm(object1 - goal) < self.move_threshold:
            return np.array([0, 0, 0, -self.grasp_effort])

        direction = (goal - hand) / np.linalg.norm(goal - hand)
        return np.clip(10.0 * direction, -1, 1)

def make(task):
    return SweepController()
