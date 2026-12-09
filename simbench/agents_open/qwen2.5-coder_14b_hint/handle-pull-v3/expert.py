import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.25
        self.gripper_closed = False

    def reset(self):
        self.phase = 0
        self.gripper_closed = False

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Move to the starting position above the handle
            target_xyz = object1_xyz + np.array([0, -0.12, -0.02])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 1
                self.gripper_closed = True
            action[3] = -1 if self.gripper_closed else 1
            return action

        if self.phase == 1:
            # Lift the handle
            target_xyz = np.array([object1_xyz[0], object1_xyz[1], self.target_z])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.abs(target_xyz[2] - hand_xyz[2]) < 0.01:
                self.phase = 2
            action[3] = -1 if self.gripper_closed else 1
            return action

        if self.phase == 2:
            # Hold the handle at the target height
            target_xyz = np.array([object1_xyz[0], object1_xyz[1], self.target_z])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action[3] = -1 if self.gripper_closed else 1
            return action

def make(task):
    return SawyerController()
