import numpy as np

class DoorLockController:
    def __init__(self):
        self.target_rotation = None
        self.rotation_step = 0.01
        self.rotation_direction = 1

    def reset(self):
        self.target_rotation = None
        self.rotation_step = 0.01
        self.rotation_direction = 1
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        goal_xyz = obs[36:]
        
        if self.target_rotation is None:
            self.target_rotation = np.array(goal_xyz) - np.array(hand_xyz)
        
        current_rotation = np.array(hand_xyz) - np.array(goal_xyz)
        rotation_error = self.target_rotation - current_rotation
        
        if np.linalg.norm(rotation_error) < 0.01:
            return np.array([0.0, 0.0, 0.0, 0.0])
        
        action = np.clip(rotation_error * self.rotation_step * self.rotation_direction, -1, 1)
        return action

def make(task):
    return DoorLockController()
