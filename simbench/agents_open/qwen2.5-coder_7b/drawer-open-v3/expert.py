import numpy as np

class DrawerPullController:
    def __init__(self):
        self.target_opening = 0.5
        self.close_threshold = 0.1
        self.open_threshold = 0.05
        self.close_speed = 0.1
        self.open_speed = 0.1
        self.close_direction = -1
        self.open_direction = 1

    def reset(self):
        self.close_direction = -1
        self.open_direction = 1

    def act(self, obs):
        gripper_opening = obs[3]
        if gripper_opening > self.target_opening + self.open_threshold:
            self.close_direction = -1
            self.open_direction = 1
        elif gripper_opening < self.target_opening - self.close_threshold:
            self.close_direction = 1
            self.open_direction = -1

        if self.close_direction == 1:
            action = np.array([0, 0, 0, self.close_speed])
        else:
            action = np.array([0, 0, 0, self.open_speed])

        return action

def make(task):
    return DrawerPullController()
