import numpy as np

class PushPuckController:
    def __init__(self):
        self.phase = 0
        self.grasp_step = 15
        self.raise_step = 10
        self.goal_tolerance = 0.05

    def reset(self):
        self.phase = 0
        return np.array([0.0, 0.0, 0.0, -1.0])  # Open gripper

    def act(self, obs):
        hand_xyz = obs[:3]
        puck_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Move hand to puck
            action = np.clip(10.0 * (puck_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(puck_xyz - hand_xyz) < 0.05:
                self.phase = 1
                return np.array([0.0, 0.0, 0.12, -1.0])  # Open gripper and raise 0.12 m
            return action

        elif self.phase == 1:
            # Descend to the puck
            if hand_xyz[2] > 0.05:
                action = np.array([0.0, 0.0, -0.1, 0.0])  # Move down
            else:
                self.phase = 2
                return np.array([0.0, 0.0, 0.0, 1.0])  # Close gripper
            return action

        elif self.phase == 2:
            # Raise hand to z 0.05-0.06
            if hand_xyz[2] < 0.06:
                action = np.array([0.0, 0.0, 0.1, 0.0])  # Move up
            else:
                self.phase = 3
                return np.array([0.0, 0.0, 0.0, 1.0])  # Close gripper
            return action

        elif self.phase == 3:
            # Move hand xy to the goal xy
            action = np.clip(10.0 * (goal_xyz[:2] - hand_xyz[:2]), -1, 1)
            if np.linalg.norm(goal_xyz[:2] - hand_xyz[:2]) < self.goal_tolerance:
                self.phase = 4
                return np.array([0.0, 0.0, 0.0, 1.0])  # Close gripper
            return action

        elif self.phase == 4:
            # Success
            return np.array([0.0, 0.0, 0.0, 0.0])

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return PushPuckController()
