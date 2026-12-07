import numpy as np

class PushMugController:
    def __init__(self):
        self.target_position = None
        self.grasp_position = None
        self.grasp_open = True
        self.grasp_close = False
        self.move_to_grasp = True
        self.move_to_goal = False
        self.grasp_count = 0

    def reset(self):
        self.target_position = None
        self.grasp_position = None
        self.grasp_open = True
        self.grasp_close = False
        self.move_to_grasp = True
        self.move_to_goal = False
        self.grasp_count = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand = obs[0:3]
        goal = self.target_position
        object1 = obs[4:7]
        object1_quat = obs[7:11]
        object2 = obs[11:18]
        object2_quat = obs[18:22]

        if self.target_position is None:
            self.target_position = obs[36:39]
            self.grasp_position = obs[4:7]

        if self.move_to_grasp:
            if np.linalg.norm(hand - self.grasp_position) < 0.01:
                self.move_to_grasp = False
                self.move_to_goal = True
                self.grasp_open = False
                self.grasp_close = True
            else:
                dx = (self.grasp_position[0] - hand[0]) * 10.0
                dy = (self.grasp_position[1] - hand[1]) * 10.0
                dz = (self.grasp_position[2] - hand[2]) * 10.0
                return np.array([dx, dy, dz, -1.0])

        if self.move_to_goal:
            if np.linalg.norm(hand - goal) < 0.01:
                self.move_to_goal = False
                self.grasp_open = True
                self.grasp_close = False
                self.grasp_count += 1
                if self.grasp_count >= 2:
                    return np.array([0.0, 0.0, 0.0, 0.0])
            else:
                dx = (goal[0] - hand[0]) * 10.0
                dy = (goal[1] - hand[1]) * 10.0
                dz = (goal[2] - hand[2]) * 10.0
                return np.array([dx, dy, dz, 1.0])

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return PushMugController()
