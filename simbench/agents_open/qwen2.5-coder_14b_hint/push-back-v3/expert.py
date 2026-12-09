import numpy as np

class SawyerPushController:
    def __init__(self):
        self.phase = 0
        self.steps = 0
        self.target_z = 0.12
        self.close_steps = 15
        self.hand_z = 0.05
        self.goal_xy_tolerance = 0.07

    def reset(self):
        self.phase = 0
        self.steps = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        puck_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:  # Open gripper
            if hand_opening < 0.99:
                return np.array([0, 0, 0, 1])
            else:
                self.phase = 1
                self.steps = 0

        if self.phase == 1:  # Move hand to puck + 0.12 z
            target_xyz = np.array([puck_xyz[0], puck_xyz[1], puck_xyz[2] + self.target_z])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 2
                self.steps = 0
            return action

        if self.phase == 2:  # Descend (stop near 0.05 z)
            target_xyz = np.array([puck_xyz[0], puck_xyz[1], self.hand_z])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 3
                self.steps = 0
            return action

        if self.phase == 3:  # Close gripper
            if self.steps < self.close_steps:
                return np.array([0, 0, 0, -1])
            else:
                self.phase = 4
                self.steps = 0
            return np.array([0, 0, 0, -1])

        if self.phase == 4:  # Keep hand z at 0.05
            target_xyz = np.array([puck_xyz[0], puck_xyz[1], self.hand_z])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action[2] = 0  # Only move in xy
            if np.linalg.norm(target_xyz[:2] - hand_xyz[:2]) < 0.01:
                self.phase = 5
                self.steps = 0
            return action

        if self.phase == 5:  # Move to goal xy
            target_xyz = np.array([goal_xyz[0], goal_xyz[1], self.hand_z])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action[2] = 0  # Only move in xy
            if np.linalg.norm(target_xyz[:2] - hand_xyz[:2]) < self.goal_xy_tolerance:
                self.phase = 6
            return action

        if self.phase == 6:  # Stay closed
            return np.array([0, 0, 0, -1])

def make(task):
    return SawyerPushController()
