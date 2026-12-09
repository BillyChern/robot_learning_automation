import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.steps = 0

    def reset(self):
        self.phase = 0
        self.steps = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        plate_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Move hand to above the plate
            target_xyz = np.array([0.06, 0, 0.10]) + plate_xyz
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action[3] = 0  # Keep the gripper open
            if np.linalg.norm(hand_xyz - target_xyz) < 0.01:
                self.phase = 1
                self.steps = 0
        elif self.phase == 1:
            # Descend to the plate
            target_xyz = np.array([0.06, 0, 0.01]) + plate_xyz
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action[3] = 0  # Keep the gripper open
            if np.linalg.norm(hand_xyz - target_xyz) < 0.01:
                self.phase = 2
                self.steps = 0
        elif self.phase == 2:
            # Drive the hand to the goal
            target_xyz = np.array([0.06, 0, 0.025]) + goal_xyz
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action[3] = 0  # Keep the gripper open
            self.steps += 1
            if self.steps >= 100 or np.linalg.norm(plate_xyz - goal_xyz) < 0.07:
                self.phase = 3

        return action

def make(task):
    return SawyerController()
