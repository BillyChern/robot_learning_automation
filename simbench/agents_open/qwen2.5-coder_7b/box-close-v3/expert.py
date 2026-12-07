import numpy as np

class SawyerPickAndPlaceController:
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

    def act(self, obs):
        hand = obs[:3]
        object1 = obs[4:7]
        goal = obs[36:39]

        if self.state == 'pick':
            if np.linalg.norm(hand - object1) < self.pick_threshold:
                self.state = 'place'
                self.pick_position = hand
                self.place_position = goal
            else:
                dx = np.clip(10.0 * (object1 - hand), -1, 1)
                dy = 0.0
                dz = 0.0
                effort = -1.0
                return np.array([dx, dy, dz, effort])

        elif self.state == 'place':
            if np.linalg.norm(hand - self.place_position) < self.place_threshold:
                self.state = 'done'
                return np.array([0.0, 0.0, 0.0, 0.0])
            else:
                dx = np.clip(10.0 * (self.place_position - hand), -1, 1)
                dy = 0.0
                dz = 0.0
                effort = 1.0
                return np.array([dx, dy, dz, effort])

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return SawyerPickAndPlaceController()
