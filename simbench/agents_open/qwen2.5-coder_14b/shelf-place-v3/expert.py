import numpy as np

class SawyerController:
    def __init__(self):
        self.stage = 0  # 0: move to puck, 1: pick up puck, 2: move to shelf, 3: place puck
        self.target_pos = None
        self.puck_pos = None
        self.shelf_pos = None

    def reset(self):
        self.stage = 0
        self.target_pos = None
        self.puck_pos = None
        self.shelf_pos = None

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        puck_pos = obs[4:7]
        goal_pos = obs[36:39]

        if self.stage == 0:
            # Move to puck
            self.target_pos = puck_pos
            self.stage = 1

        elif self.stage == 1:
            # Pick up puck
            if np.linalg.norm(hand_pos - puck_pos) < 0.02:
                self.puck_pos = puck_pos
                self.stage = 2
                self.target_pos = goal_pos

        elif self.stage == 2:
            # Move to shelf
            if np.linalg.norm(hand_pos - self.target_pos) < 0.02:
                self.stage = 3

        elif self.stage == 3:
            # Place puck
            if np.linalg.norm(hand_pos - self.target_pos) < 0.02:
                self.stage = 0

        # Calculate action
        action = np.zeros(4)
        if self.target_pos is not None:
            action[:3] = np.clip(10.0 * (self.target_pos - hand_pos), -1, 1)
        if self.stage == 1:
            action[3] = -1.0  # Close gripper
        elif self.stage == 3:
            action[3] = 1.0  # Open gripper

        return action

def make(task):
    return SawyerController()
