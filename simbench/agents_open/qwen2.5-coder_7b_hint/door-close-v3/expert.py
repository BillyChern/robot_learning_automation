import numpy as np

class DoorCloser:
    def __init__(self):
        self.phase = 0
        self.target = np.array([0.254, 0.692, 0.15])  # Goal position of the handle
        self.threshold = 0.08  # Threshold for success

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand = obs[:3]
        handle = obs[4:7]
        gripper_open = obs[3]

        if gripper_open < 0.99:
            return np.array([0, 0, 0, 1])  # Open the gripper

        if self.phase == 0:
            # Move hand to goal + (0.10, -0.15, 0)
            target = self.target + np.array([0.10, -0.15, 0])
            action = np.clip(10.0 * (target - hand), -1, 1)
            if np.linalg.norm(target - hand) < 0.05:
                self.phase = 1
            return action

        if self.phase == 1:
            # Move hand to the goal itself
            action = np.clip(10.0 * (self.target - hand), -1, 1)
            if np.linalg.norm(self.target - hand) < self.threshold:
                self.phase = 2
            return action

        if self.phase == 2:
            # Hold the handle
            return np.array([0, 0, 0, 0])

        return np.array([0, 0, 0, 0])

def make(task):
    return DoorCloser()
