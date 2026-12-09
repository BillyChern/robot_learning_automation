import numpy as np

class WindowOpenerController:
    def __init__(self):
        self.phase = 0
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_z = 0.0
        self.handle_start_x = 0.0
        self.handle_start_y = 0.0
        self.handle_start_z = 0.0

    def reset(self):
        self.phase = 0
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_z = 0.0
        self.handle_start_x = 0.0
        self.handle_start_y = 0.0
        self.handle_start_z = 0.0

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        handle_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Move hand to handle position
            self.target_x = handle_xyz[0] - 0.04
            self.target_y = handle_xyz[1] - 0.05
            self.target_z = handle_xyz[2]
            self.phase = 1

        elif self.phase == 1:
            # Align hand with handle
            self.target_x = handle_xyz[0] - 0.04
            self.target_y = handle_xyz[1]
            self.target_z = handle_xyz[2]
            if np.linalg.norm(hand_xyz[:2] - handle_xyz[:2]) < 0.01:
                self.phase = 2
                self.handle_start_x = handle_xyz[0]
                self.handle_start_y = handle_xyz[1]
                self.handle_start_z = handle_xyz[2]

        elif self.phase == 2:
            # Push handle to goal position
            self.target_x = self.handle_start_x + 0.25
            self.target_y = self.handle_start_y
            self.target_z = self.handle_start_z
            if np.abs(hand_xyz[0] - self.target_x) < 0.05:
                self.phase = 3

        elif self.phase == 3:
            # Maintain position
            self.target_x = self.handle_start_x + 0.25
            self.target_y = self.handle_start_y
            self.target_z = self.handle_start_z

        # Calculate action
        action_dx = np.clip(10.0 * (self.target_x - hand_xyz[0]), -1, 1)
        action_dy = np.clip(10.0 * (self.target_y - hand_xyz[1]), -1, 1)
        action_dz = np.clip(10.0 * (self.target_z - hand_xyz[2]), -1, 1)
        action_finger = 0.0  # Keep gripper open

        return np.array([action_dx, action_dy, action_dz, action_finger])

def make(task):
    return WindowOpenerController()
