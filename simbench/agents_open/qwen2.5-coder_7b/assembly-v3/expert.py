import numpy as np

class SawyerNutPegController:
    def __init__(self):
        self.state = 'pick'
        self.pick_threshold = 0.01
        self.place_threshold = 0.01
        self.pick_position = None
        self.place_position = None

    def reset(self):
        self.state = 'pick'
        self.pick_position = None
        self.place_position = None
        return np.zeros(4)

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.state == 'pick':
            if np.linalg.norm(hand_xyz - object1_xyz) < self.pick_threshold:
                self.state = 'place'
                self.pick_position = object1_xyz
                self.place_position = goal_xyz
                return np.array([0, 0, 0, -1])  # Open gripper
            else:
                return np.clip(10.0 * (object1_xyz - hand_xyz), -1, 1)

        elif self.state == 'place':
            if np.linalg.norm(hand_xyz - self.place_position) < self.place_threshold:
                return np.array([0, 0, 0, 1])  # Close gripper
            else:
                return np.clip(10.0 * (self.place_position - hand_xyz), -1, 1)

# Usage
def make(task):
    return SawyerNutPegController()
