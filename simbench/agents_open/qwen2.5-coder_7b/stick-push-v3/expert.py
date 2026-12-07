import numpy as np

class SawyerController:
    def __init__(self):
        self.grasp_threshold = 0.01
        self.move_threshold = 0.01
        self.pickup_threshold = 0.01
        self.push_threshold = 0.01
        self.grasp_effort = 0.5
        self.move_effort = 0.1
        self.pickup_effort = 0.3
        self.push_effort = 0.2
        self.grasp_distance = 0.05
        self.move_distance = 0.05
        self.pickup_distance = 0.05
        self.push_distance = 0.05
        self.grasp_time = 50
        self.move_time = 50
        self.pickup_time = 50
        self.push_time = 50
        self.grasp_count = 0
        self.move_count = 0
        self.pickup_count = 0
        self.push_count = 0
        self.grasp_done = False
        self.move_done = False
        self.pickup_done = False
        self.push_done = False

    def reset(self):
        self.grasp_count = 0
        self.move_count = 0
        self.pickup_count = 0
        self.push_count = 0
        self.grasp_done = False
        self.move_done = False
        self.pickup_done = False
        self.push_done = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if not self.grasp_done:
            if not self.grasp_count < self.grasp_time:
                self.grasp_done = True
            else:
                self.grasp_count += 1
                return np.array([0.0, 0.0, 0.0, self.grasp_effort])

        if not self.move_done:
            if not self.move_count < self.move_time:
                self.move_done = True
            else:
                self.move_count += 1
                return np.array([np.clip(10.0 * (object1_xyz - hand_xyz), -1, 1), 0.0, 0.0, self.move_effort])

        if not self.pickup_done:
            if not self.pickup_count < self.pickup_time:
                self.pickup_done = True
            else:
                self.pickup_count += 1
                return np.array([0.0, 0.0, 0.0, -self.pickup_effort])

        if not self.push_done:
            if not self.push_count < self.push_time:
                self.push_done = True
            else:
                self.push_count += 1
                return np.array([np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1), 0.0, 0.0, self.push_effort])

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return SawyerController()
