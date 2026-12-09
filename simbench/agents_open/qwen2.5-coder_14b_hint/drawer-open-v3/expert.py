import numpy as np

class DrawerController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.10
        self.target_y = 0.54
        self.handle_z = 0.09
        self.handle_y = 0.73
        self.goal_tolerance = 0.03

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        handle_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Move hand to handle position + 0.10 m z
            target_xyz = np.array([handle_xyz[0], handle_xyz[1], self.target_z])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz[:2] - hand_xyz[:2]) < 0.01 and abs(target_xyz[2] - hand_xyz[2]) < 0.01:
                self.phase = 1
            return np.array([action[0], action[1], action[2], 0.0])

        elif self.phase == 1:
            # Descend to handle z - 0.01
            target_xyz = np.array([handle_xyz[0], handle_xyz[1], self.handle_z - 0.01])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 2
            return np.array([action[0], action[1], action[2], 0.0])

        elif self.phase == 2:
            # Move hand in -y to the goal y keeping x and z fixed
            target_xyz = np.array([handle_xyz[0], self.target_y, self.handle_z - 0.01])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if abs(target_xyz[1] - hand_xyz[1]) < self.goal_tolerance:
                self.phase = 3
            return np.array([action[0], action[1], action[2], 0.0])

        elif self.phase == 3:
            # Check if the handle is within 0.03 m of the goal
            if np.linalg.norm(handle_xyz - goal_xyz) < self.goal_tolerance:
                return np.array([0.0, 0.0, 0.0, 0.0])  # Success
            else:
                return np.array([0.0, 0.0, 0.0, 0.0])  # Failure

def make(task):
    return DrawerController()
