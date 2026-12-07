import numpy as np

class NutAndPegController:
    def __init__(self):
        self.stage = 0
        self.target_height = 0.05
        self.lift_height = 0.15
        self.goal_tolerance = 0.02

    def reset(self):
        self.stage = 0

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        object1_pos = obs[4:7]
        goal_pos = obs[36:39]

        if self.stage == 0:  # Move to object
            action = np.clip(10.0 * (object1_pos - hand_pos), -1, 1)
            if np.linalg.norm(hand_pos - object1_pos) < self.goal_tolerance:
                self.stage = 1
                action[3] = -1.0  # Close gripper
            return action

        elif self.stage == 1:  # Close gripper
            if hand_opening < 0.05:
                self.stage = 2
                action = np.zeros(4)
                action[2] = 1.0  # Lift up
            else:
                action = np.array([0, 0, 0, -1.0])
            return action

        elif self.stage == 2:  # Lift up
            if hand_pos[2] > self.lift_height:
                self.stage = 3
                action = np.clip(10.0 * (goal_pos - hand_pos), -1, 1)
                action[2] = 0.0  # Move to goal height
            else:
                action = np.array([0, 0, 1.0, 0.0])
            return action

        elif self.stage == 3:  # Move to goal
            action = np.clip(10.0 * (goal_pos - hand_pos), -1, 1)
            if np.linalg.norm(hand_pos - goal_pos) < self.goal_tolerance:
                self.stage = 4
                action[3] = 1.0  # Open gripper
            return action

        elif self.stage == 4:  # Open gripper
            if hand_opening > 0.95:
                self.stage = 0
                action = np.zeros(4)
            else:
                action = np.array([0, 0, 0, 1.0])
            return action

        else:
            return np.zeros(4)

def make(task):
    return NutAndPegController()
