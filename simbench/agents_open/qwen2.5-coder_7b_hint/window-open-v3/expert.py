import numpy as np

class WindowHandleController:
    def __init__(self):
        self.phase = 0
        self.target_x = 0.25
        self.target_y = 0.4
        self.target_z = 0.196

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        handle_x, handle_y, handle_z = obs[4], obs[5], obs[6]
        gripper_open = obs[3]

        if gripper_open < 0.5:
            return np.array([0, 0, 0, 1])  # Open the gripper

        if self.phase == 0:
            # Move hand to handle + (-0.04, -0.05, 0)
            dx = np.clip(10.0 * (handle_x - 0.04 - hand_x), -1, 1)
            dy = np.clip(10.0 * (handle_y - 0.05 - hand_y), -1, 1)
            dz = 0
            return np.array([dx, dy, dz, 0])

        elif self.phase == 1:
            # Move hand to handle + (-0.04, 0, 0)
            dx = np.clip(10.0 * (handle_x - 0.04 - hand_x), -1, 1)
            dy = 0
            dz = 0
            return np.array([dx, dy, dz, 0])

        elif self.phase == 2:
            # Push the hand in +x to handle start x + 0.25 at the same y and z
            dx = np.clip(10.0 * (self.target_x - hand_x), -1, 1)
            dy = 0
            dz = 0
            return np.array([dx, dy, dz, 0])

        else:
            return np.array([0, 0, 0, 0])  # Should not reach here

def make(task):
    return WindowHandleController()
