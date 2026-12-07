import numpy as np

class BasketballDunkController:
    def __init__(self):
        self.state = 'pick_up'
        self.pick_up_threshold = 0.05
        self.dunk_threshold = 0.05
        self.pick_up_position = None
        self.dunk_position = None
        self.pick_up_time = 0
        self.dunk_time = 0

    def reset(self):
        self.state = 'pick_up'
        self.pick_up_position = None
        self.dunk_position = None
        self.pick_up_time = 0
        self.dunk_time = 0

    def act(self, obs):
        gripper_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.state == 'pick_up':
            if np.linalg.norm(gripper_xyz - object1_xyz) < self.pick_up_threshold:
                self.state = 'dunk'
                self.dunk_position = goal_xyz
                self.dunk_time = 0
            else:
                action = np.clip(10.0 * (object1_xyz - gripper_xyz), -1, 1)
                action[3] = -1.0  # Open gripper
                return action

        elif self.state == 'dunk':
            if np.linalg.norm(gripper_xyz - self.dunk_position) < self.dunk_threshold:
                self.state = 'done'
                return np.zeros(4)
            else:
                action = np.clip(10.0 * (self.dunk_position - gripper_xyz), -1, 1)
                action[3] = 1.0  # Close gripper
                return action

        return np.zeros(4)

def make(task):
    return BasketballDunkController()
