import numpy as np

class WindowSlideController:
    def __init__(self):
        self.target_position = None
        self.grabbed = False
        self.grabbing = False
        self.grabbing_distance = 0.05
        self.close_distance = 0.01
        self.close_effort = 0.5

    def reset(self):
        self.target_position = None
        self.grabbed = False
        self.grabbing = False

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.target_position is None:
            self.target_position = goal_xyz

        if not self.grabbed:
            if np.linalg.norm(hand_xyz - object1_xyz) < self.grabbing_distance:
                self.grabbing = True
                self.grabbed = True
                return np.array([0, 0, 0, -self.close_effort])  # Open gripper

        if self.grabbed:
            if np.linalg.norm(hand_xyz - self.target_position) < self.close_distance:
                return np.array([0, 0, 0, self.close_effort])  # Close gripper

            return np.clip(10.0 * (self.target_position - hand_xyz), -1, 1)

        return np.array([0, 0, 0, 0])

def make(task):
    return WindowSlideController()
