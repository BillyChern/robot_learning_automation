import numpy as np

class PegInHoleController:
    def __init__(self):
        self.grasp_threshold = 0.05
        self.place_threshold = 0.05
        self.grasp_effort = 0.5
        self.place_effort = -0.5
        self.grasp_duration = 50
        self.place_duration = 50
        self.grasp_count = 0
        self.place_count = 0

    def reset(self):
        self.grasp_count = 0
        self.place_count = 0
        return np.array([0.0, 0.0, 0.0, self.grasp_effort])

    def act(self, obs):
        hand = obs[:3]
        object1 = obs[4:7]
        goal = obs[36:39]

        if self.grasp_count < self.grasp_duration:
            # Move towards the object
            action = np.clip(10.0 * (object1 - hand), -1, 1)
            action[3] = self.grasp_effort
            self.grasp_count += 1
            return action

        if self.place_count < self.place_duration:
            # Move towards the goal
            action = np.clip(10.0 * (goal - hand), -1, 1)
            action[3] = self.place_effort
            self.place_count += 1
            return action

        # If we reach here, we have completed the task
        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return PegInHoleController()
