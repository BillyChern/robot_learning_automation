import numpy as np

class PressHandleController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.075
        self.close_gripper = False

    def reset(self):
        self.phase = 0
        self.close_gripper = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        handle_x, handle_y, handle_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if self.phase == 0:
            # Move hand to handle
            dx = np.clip(10.0 * (handle_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (handle_y - hand_y), -1, 1)
            dz = np.clip(10.0 * (handle_z + 0.05 - hand_z), -1, 1)
            if abs(dz) < 0.01:
                self.phase = 1
                self.close_gripper = True
        elif self.phase == 1:
            # Drive to goal
            dx = np.clip(10.0 * (goal_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (goal_y - hand_y), -1, 1)
            dz = np.clip(10.0 * (self.target_z - hand_z), -1, 1)
            if abs(dz) < 0.02:
                self.phase = 2
        else:
            # Close gripper
            if not self.close_gripper:
                return np.array([0.0, 0.0, 0.0, 1.0])
            return np.array([0.0, 0.0, 0.0, 0.0])

        if self.close_gripper:
            return np.array([dx, dy, dz, 1.0])
        else:
            return np.array([dx, dy, dz, 0.0])

def make(task):
    return PressHandleController()
