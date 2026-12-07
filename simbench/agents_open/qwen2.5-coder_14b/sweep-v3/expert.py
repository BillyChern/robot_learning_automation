import numpy as np

class SawyerController:
    def __init__(self):
        self.stage = 0  # 0: move to puck, 1: pick up puck, 2: move to goal, 3: place puck
        self.target_position = None
        self.puck_position = None
        self.goal_position = None

    def reset(self):
        self.stage = 0
        self.target_position = None
        self.puck_position = None
        self.goal_position = None

    def act(self, obs):
        hand_position = obs[:3]
        hand_opening = obs[3]
        puck_position = obs[4:7]
        goal_position = obs[36:39]

        if self.stage == 0:  # Move to puck
            self.puck_position = puck_position
            self.target_position = puck_position
            self.stage = 1

        elif self.stage == 1:  # Pick up puck
            if hand_opening > 0.5:
                action = np.clip(10.0 * (self.target_position - hand_position), -1, 1)
                action[3] = -1.0  # Close gripper
                if np.linalg.norm(hand_position - self.target_position) < 0.01:
                    self.stage = 2
            else:
                action = np.array([0.0, 0.0, 0.0, 0.0])  # Wait for gripper to close

        elif self.stage == 2:  # Move to goal
            self.target_position = goal_position
            action = np.clip(10.0 * (self.target_position - hand_position), -1, 1)
            action[3] = 0.0  # Keep gripper closed
            if np.linalg.norm(hand_position - self.target_position) < 0.01:
                self.stage = 3

        elif self.stage == 3:  # Place puck
            action = np.array([0.0, 0.0, 0.0, 1.0])  # Open gripper
            if hand_opening > 0.5:
                self.stage = 0  # Reset for next puck

        return action

def make(task):
    return SawyerController()
