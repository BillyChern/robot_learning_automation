import numpy as np

class ButtonPressController:
    def __init__(self):
        self.target_height = 0.215
        self.target_distance = 0.05
        self.close_threshold = 0.01
        self.open_threshold = 0.05
        self.close_effort = 0.5
        self.open_effort = -0.5
        self.move_speed = 0.1

    def reset(self):
        self.state = 'approach'
        self.close_count = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        object_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.state == 'approach':
            if np.linalg.norm(hand_xyz - goal_xyz) < self.target_distance:
                self.state = 'close'
            else:
                dx = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)
                return np.array([dx[0], dx[1], dx[2], 0.0])

        if self.state == 'close':
            if np.linalg.norm(hand_xyz - goal_xyz) < self.close_threshold:
                self.close_count += 1
                if self.close_count >= 10:
                    self.state = 'open'
            else:
                dx = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)
                return np.array([dx[0], dx[1], dx[2], self.close_effort])

        if self.state == 'open':
            if np.linalg.norm(hand_xyz - goal_xyz) > self.open_threshold:
                dx = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)
                return np.array([dx[0], dx[1], dx[2], self.open_effort])
            else:
                return np.array([0.0, 0.0, 0.0, self.open_effort])

def make(task):
    return ButtonPressController()
