import numpy as np

class SawyerPickAndPlaceController:
    def __init__(self):
        self.pick_threshold = 0.01
        self.place_threshold = 0.01
        self.pick_position = None
        self.place_position = None
        self.state = 'pick'

    def reset(self, obs):
        self.pick_position = np.array(obs[4:7])
        self.place_position = np.array(obs[36:39])
        self.state = 'pick'
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand = np.array(obs[0:3])
        object1 = np.array(obs[4:7])
        gripper_opening = obs[3]

        if self.state == 'pick':
            if np.linalg.norm(hand - object1) < self.pick_threshold and gripper_opening > 0.5:
                action = np.array([0.0, 0.0, 0.0, -1.0])  # Close gripper
                self.state = 'place'
            else:
                action = np.clip(10.0 * (object1 - hand), -1, 1)  # Move towards object
        elif self.state == 'place':
            if np.linalg.norm(hand - self.place_position) < self.place_threshold and gripper_opening < 0.5:
                action = np.array([0.0, 0.0, 0.0, 1.0])  # Open gripper
            else:
                action = np.clip(10.0 * (self.place_position - hand), -1, 1)  # Move towards place

        return action

def make(task):
    return SawyerPickAndPlaceController()
