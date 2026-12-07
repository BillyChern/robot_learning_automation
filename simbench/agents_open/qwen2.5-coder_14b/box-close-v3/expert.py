import numpy as np

class LidAndBoxController:
    def __init__(self):
        self.stage = 0  # 0: move to lid, 1: pick up lid, 2: move to box, 3: place lid
        self.target_pos = None
        self.target_quat = None
        self.lid_picked_up = False

    def reset(self):
        self.stage = 0
        self.target_pos = None
        self.target_quat = None
        self.lid_picked_up = False

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        lid_pos = obs[4:7]
        lid_quat = obs[7:11]
        goal_pos = obs[36:39]

        if self.stage == 0:
            # Move to the lid
            self.target_pos = lid_pos
            self.stage = 1

        elif self.stage == 1:
            # Pick up the lid
            if np.linalg.norm(hand_pos - lid_pos) < 0.02:
                if hand_opening > 0.5:
                    return np.array([0, 0, -0.1, -1])  # Move down and close the gripper
                else:
                    self.lid_picked_up = True
                    self.stage = 2
            else:
                return np.clip(10.0 * (self.target_pos - hand_pos), -1, 1)

        elif self.stage == 2:
            # Move to the box
            self.target_pos = goal_pos
            self.stage = 3

        elif self.stage == 3:
            # Place the lid on the box
            if np.linalg.norm(hand_pos - goal_pos) < 0.02:
                if hand_opening < 0.5:
                    return np.array([0, 0, 0.1, 1])  # Move up and open the gripper
                else:
                    self.reset()
            else:
                return np.clip(10.0 * (self.target_pos - hand_pos), -1, 1)

        return np.zeros(4)

def make(task):
    return LidAndBoxController()
