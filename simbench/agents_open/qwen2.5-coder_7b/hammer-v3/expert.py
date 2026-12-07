import numpy as np

class HammerNailController:
    def __init__(self):
        self.state = 'pick_up_hammer'
        self.pick_up_threshold = 0.01
        self.place_threshold = 0.01
        self.pick_up_position = None
        self.place_position = None

    def reset(self):
        self.state = 'pick_up_hammer'
        self.pick_up_position = None
        self.place_position = None
        return np.zeros(4)

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.state == 'pick_up_hammer':
            if np.linalg.norm(hand_xyz - object1_xyz) < self.pick_up_threshold:
                self.state = 'place_hammer'
                self.pick_up_position = hand_xyz
                self.place_position = goal_xyz
            else:
                action = np.clip(10.0 * (object1_xyz - hand_xyz), -1, 1)
                return action

        elif self.state == 'place_hammer':
            if np.linalg.norm(hand_xyz - self.place_position) < self.place_threshold:
                self.state = 'pick_up_nail'
                self.pick_up_position = hand_xyz
            else:
                action = np.clip(10.0 * (self.place_position - hand_xyz), -1, 1)
                return action

        elif self.state == 'pick_up_nail':
            if np.linalg.norm(hand_xyz - object1_xyz) < self.pick_up_threshold:
                self.state = 'place_nail'
                self.pick_up_position = hand_xyz
                self.place_position = goal_xyz
            else:
                action = np.clip(10.0 * (object1_xyz - hand_xyz), -1, 1)
                return action

        elif self.state == 'place_nail':
            if np.linalg.norm(hand_xyz - self.place_position) < self.place_threshold:
                self.state = 'done'
            else:
                action = np.clip(10.0 * (self.place_position - hand_xyz), -1, 1)
                return action

        return np.zeros(4)

def make(task):
    return HammerNailController()
