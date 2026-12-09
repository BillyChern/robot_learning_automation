import numpy as np

class FaucetController:
    def __init__(self):
        self.phase = 0
        self.target_handle_pos = np.array([0.175, 0.821, 0.114])
        self.target_handle_rot = np.array([0.0, 0.0, 0.0])
        self.target_gripper_pos = np.array([0.005, 0.4, 0.196])
        self.target_gripper_opening = 1.0
        self.step_count = 0

    def reset(self):
        self.phase = 0
        self.step_count = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_pos = obs[:3]
        handle_pos = obs[4:7]
        handle_rot = obs[7:11]
        gripper_opening = obs[3]

        if self.phase == 0:
            # Move hand to handle
            dx = np.clip(10.0 * (handle_pos - hand_pos), -1, 1)
            dy = 0.0
            dz = np.clip(10.0 * (0.12 - hand_pos[2]), -1, 1)
            effort = 0.0
            if np.linalg.norm(dx) < 0.01 and np.abs(dz) < 0.01:
                self.phase = 1
                self.step_count = 0
            return np.array([dx[0], dy, dz, effort])

        elif self.phase == 1:
            # Descend to handle
            dx = np.clip(10.0 * (handle_pos - hand_pos), -1, 1)
            dy = 0.0
            dz = np.clip(10.0 * (-0.01 - hand_pos[2]), -1, 1)
            effort = 0.0
            if np.linalg.norm(dx) < 0.01 and np.abs(dz) < 0.01:
                self.phase = 2
                self.step_count = 0
            return np.array([dx[0], dy, dz, effort])

        elif self.phase == 2:
            # Drive hand to goal
            dx = np.clip(10.0 * (self.target_handle_pos - hand_pos), -1, 1)
            dy = np.clip(10.0 * (self.target_handle_pos[1] - hand_pos[1]), -1, 1)
            dz = np.clip(10.0 * (self.target_handle_pos[2] - hand_pos[2]), -1, 1)
            effort = 0.0
            if np.linalg.norm(dx) < 0.07 and np.linalg.norm(dy) < 0.07 and np.abs(dz) < 0.07:
                self.phase = 3
                self.step_count = 0
            return np.array([dx[0], dy, dz, effort])

        elif self.phase == 3:
            # Close gripper
            effort = -1.0
            return np.array([0.0, 0.0, 0.0, effort])

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return FaucetController()
