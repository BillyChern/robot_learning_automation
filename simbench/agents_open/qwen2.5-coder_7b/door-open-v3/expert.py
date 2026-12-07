import numpy as np

class DoorOpener:
    def __init__(self):
        self.goal = None
        self.object1 = None
        self.object2 = None
        self.opening = None
        self.step_count = 0

    def reset(self, obs):
        self.goal = obs[36:39]
        self.object1 = obs[4:7]
        self.object2 = obs[11:18]
        self.opening = obs[3]
        self.step_count = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        self.goal = obs[36:39]
        self.object1 = obs[4:7]
        self.object2 = obs[11:18]
        self.opening = obs[3]
        self.step_count += 1

        if self.opening < 0.95:
            return np.array([0.0, 0.0, 0.0, 1.0])  # Open the gripper
        else:
            # Move towards the goal
            hand = obs[0:3]
            goal = self.goal
            action = np.clip(10.0 * (goal - hand), -1, 1)
            return action

def make(task):
    return DoorOpener()
