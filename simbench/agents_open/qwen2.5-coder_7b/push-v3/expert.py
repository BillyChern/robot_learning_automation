import numpy as np

class PushPuckController:
    def __init__(self):
        self.target_position = None
        self.grabbed = False
        self.grabbing_distance = 0.05
        self.grabbing_effort = 0.5
        self.releasing_effort = -0.5
        self.moving_speed = 0.1

    def reset(self, goal):
        self.target_position = np.array(goal)
        self.grabbed = False

    def act(self, obs):
        hand_pos = obs[:3]
        puck_pos = obs[4:7]
        puck_quat = obs[7:11]
        goal = obs[36:39]

        if not self.grabbed:
            if np.linalg.norm(hand_pos - puck_pos) < self.grabbing_distance:
                return np.array([0, 0, 0, self.grabbing_effort])
            else:
                return np.clip(10.0 * (puck_pos - hand_pos), -1, 1)

        else:
            if np.linalg.norm(hand_pos - self.target_position) < self.grabbing_distance:
                return np.array([0, 0, 0, self.releasing_effort])
            else:
                return np.clip(10.0 * (self.target_position - hand_pos), -1, 1)

def make(task):
    return PushPuckController()
