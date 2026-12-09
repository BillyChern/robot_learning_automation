import numpy as np

class PushButtonController:
    def __init__(self):
        self.phase = 0
        self.button_pos = None
        self.goal_pos = None

    def reset(self):
        self.phase = 0
        return np.array([0.0, 0.0, 0.0, 1.0])  # Close gripper

    def act(self, obs):
        if self.button_pos is None:
            self.button_pos = obs[4:7]
            self.goal_pos = obs[36:39]

        if self.phase == 0:
            # Move hand to button position
            dx = np.clip(10.0 * (self.button_pos[0] - obs[0]), -1, 1)
            dy = np.clip(10.0 * (self.button_pos[1] - obs[1]), -1, 1)
            dz = np.clip(10.0 * (self.button_pos[2] - obs[2]), -1, 1)
            action = np.array([dx, dy, dz, 1.0])  # Close gripper
            if np.abs(dx) < 0.01 and np.abs(dy) < 0.01 and np.abs(dz) < 0.01:
                self.phase = 1
        elif self.phase == 1:
            # Push button to goal position
            dx = np.clip(10.0 * (self.goal_pos[0] - obs[0]), -1, 1)
            dy = np.clip(10.0 * (self.goal_pos[1] - obs[1]), -1, 1)
            dz = np.clip(10.0 * (self.goal_pos[2] - obs[2]), -1, 1)
            action = np.array([dx, dy, dz, 1.0])  # Close gripper
            if np.abs(dx) < 0.01 and np.abs(dy) < 0.02 and np.abs(dz) < 0.01:
                self.phase = 2
        else:
            action = np.array([0.0, 0.0, 0.0, 1.0])  # Close gripper

        return action

def make(task):
    return PushButtonController()
