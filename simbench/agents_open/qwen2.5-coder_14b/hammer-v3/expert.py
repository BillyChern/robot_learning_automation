import numpy as np

class HammerNailController:
    def __init__(self):
        self.stage = 0  # 0: move to hammer, 1: pick up hammer, 2: move to nail, 3: drive nail
        self.target_position = None
        self.target_orientation = None
        self.gripper_open = True

    def reset(self):
        self.stage = 0
        self.target_position = None
        self.target_orientation = None
        self.gripper_open = True

    def act(self, obs):
        hand_position = obs[:3]
        hand_opening = obs[3]
        hammer_position = obs[4:7]
        nail_position = obs[11:14]

        if self.stage == 0:  # Move to hammer
            self.target_position = hammer_position
            self.gripper_open = True
            self.stage = 1

        elif self.stage == 1:  # Pick up hammer
            if np.linalg.norm(hand_position - hammer_position) < 0.05:
                self.gripper_open = False
                self.stage = 2

        elif self.stage == 2:  # Move to nail
            if not self.gripper_open:
                self.target_position = nail_position
                self.stage = 3

        elif self.stage == 3:  # Drive nail
            if np.linalg.norm(hand_position - nail_position) < 0.05:
                self.gripper_open = True
                self.stage = 4  # Done

        # Calculate action
        action = np.zeros(4)
        if self.target_position is not None:
            direction = np.clip(10.0 * (self.target_position - hand_position), -1, 1)
            action[:3] = direction

        if self.gripper_open:
            action[3] = -1.0
        else:
            action[3] = 1.0

        return action

def make(task):
    return HammerNailController()
