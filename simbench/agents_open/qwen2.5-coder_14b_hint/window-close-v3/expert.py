import numpy as np

class WindowCloserController:
    def __init__(self):
        self.phase = 0
        self.handle_position = None
        self.handle_read_steps = 0

    def reset(self):
        self.phase = 0
        self.handle_position = None
        self.handle_read_steps = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        if self.handle_read_steps < 5:
            self.handle_position = obs[4:7]
            self.handle_read_steps += 1
            return np.array([0.0, 0.0, 0.0, 0.0])

        if self.phase == 0:
            # Move hand to handle position
            target = self.handle_position + np.array([0.04, -0.05, 0.0])
            action = np.clip(10.0 * (target - obs[0:3]), -1, 1)
            if np.linalg.norm(target - obs[0:3]) < 0.01:
                self.phase = 1
            return np.array([action[0], action[1], action[2], 0.0])

        elif self.phase == 1:
            # Align hand with handle position
            target = self.handle_position + np.array([0.04, 0.0, 0.0])
            action = np.clip(10.0 * (target - obs[0:3]), -1, 1)
            if np.linalg.norm(target - obs[0:3]) < 0.01:
                self.phase = 2
            return np.array([action[0], action[1], action[2], 0.0])

        elif self.phase == 2:
            # Push handle to close the window
            target = np.array([obs[36] - 0.25, obs[4] + 0.04, obs[5]])
            action = np.clip(10.0 * (target - obs[0:3]), -1, 1)
            if np.abs(obs[0] - obs[36] + 0.25) < 0.05:
                self.phase = 3
            return np.array([action[0], action[1], action[2], 0.0])

        elif self.phase == 3:
            # Close the gripper
            return np.array([0.0, 0.0, 0.0, 1.0])

        else:
            # Hold the position
            return np.array([0.0, 0.0, 0.0, 1.0])

def make(task):
    return WindowCloserController()
