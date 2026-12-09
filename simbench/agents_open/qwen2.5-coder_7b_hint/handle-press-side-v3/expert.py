import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.target_z = None

    def reset(self):
        self.phase = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Move hand to handle height
            target_z = object1_xyz[2] + 0.05
            action = np.array([0.0, 0.0, target_z - hand_xyz[2], 0.0])
            if np.abs(target_z - hand_xyz[2]) < 0.01:
                self.phase = 1
                self.target_z = goal_xyz[2] - 0.05
            return action

        elif self.phase == 1:
            # Move hand to goal height
            action = np.array([0.0, 0.0, self.target_z - hand_xyz[2], 0.0])
            if np.abs(self.target_z - hand_xyz[2]) < 0.01:
                self.phase = 2
            return action

        elif self.phase == 2:
            # Close gripper
            return np.array([0.0, 0.0, 0.0, -1.0])

        else:
            return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return SawyerController()
