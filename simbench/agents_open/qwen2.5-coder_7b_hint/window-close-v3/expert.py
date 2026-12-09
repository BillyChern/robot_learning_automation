import numpy as np

class WindowSlideController:
    def __init__(self):
        self.phase = 0
        self.handle_pos = None
        self.target_x = 0.2 - 0.25  # Target x position for the handle

    def reset(self):
        self.phase = 0
        self.handle_pos = None
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        if self.handle_pos is None:
            if self.phase == 0:
                self.phase = 1
                return np.array([0.04, -0.05, 0.0, 0.0])  # Move to handle position
            else:
                self.handle_pos = obs[4:7]
                self.phase = 2
                return np.array([0.04, 0.0, 0.0, 0.0])  # Move to handle position

        handle_pos = obs[4:7]
        current_x = handle_pos[0]
        target_x = self.target_x

        if self.phase == 2:
            dx = target_x - current_x
            if abs(dx) < 0.05:
                return np.array([0.0, 0.0, 0.0, -1.0])  # Close the gripper
            else:
                return np.array([dx, 0.0, 0.0, 0.0])  # Push the handle in -x

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return WindowSlideController()
