import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.steps_in_phase = 0
        self.target_z = 0.0
        self.target_xy = np.zeros(2)
        self.target_opening = 0.0

    def reset(self):
        self.phase = 0
        self.steps_in_phase = 0
        self.target_z = 0.0
        self.target_xy = np.zeros(2)
        self.target_opening = 0.0

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        mug_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:  # Open the gripper
            if hand_opening > 0.9:
                self.phase = 1
                self.steps_in_phase = 0
                self.target_z = mug_xyz[2] + 0.12
                self.target_xy = mug_xyz[:2]
            return np.array([0, 0, 0, 1.0])

        if self.phase == 1:  # Move hand to mug + 0.12 z
            if np.linalg.norm(hand_xyz[:2] - self.target_xy) < 0.01 and abs(hand_xyz[2] - self.target_z) < 0.01:
                self.phase = 2
                self.steps_in_phase = 0
                self.target_z = mug_xyz[2] + 0.03
            else:
                action = np.clip(10.0 * (np.array([self.target_xy[0], self.target_xy[1], self.target_z]) - hand_xyz), -1, 1)
                action[3] = 0.0
                return action

        if self.phase == 2:  # Descend to mug z + 0.03
            if abs(hand_xyz[2] - self.target_z) < 0.01:
                self.phase = 3
                self.steps_in_phase = 0
                self.target_opening = 0.0
            else:
                action = np.clip(10.0 * (np.array([hand_xyz[0], hand_xyz[1], self.target_z]) - hand_xyz), -1, 1)
                action[3] = 0.0
                return action

        if self.phase == 3:  # Close the gripper
            if self.steps_in_phase >= 15:
                self.phase = 4
                self.steps_in_phase = 0
                self.target_z = 0.05
            else:
                self.steps_in_phase += 1
                return np.array([0, 0, 0, -1.0])

        if self.phase == 4:  # Raise hand to z 0.05-0.08
            if hand_xyz[2] > 0.07:
                self.phase = 5
                self.steps_in_phase = 0
                self.target_xy = goal_xyz[:2]
                self.target_z = goal_xyz[2] + 0.03
            else:
                action = np.clip(10.0 * (np.array([hand_xyz[0], hand_xyz[1], 0.07]) - hand_xyz), -1, 1)
                action[3] = 0.0
                return action

        if self.phase == 5:  # Move to goal xy with hand z goal + 0.03
            if np.linalg.norm(hand_xyz[:2] - self.target_xy) < 0.01 and abs(hand_xyz[2] - self.target_z) < 0.01:
                self.phase = 6
                self.steps_in_phase = 0
            else:
                action = np.clip(10.0 * (np.array([self.target_xy[0], self.target_xy[1], self.target_z]) - hand_xyz), -1, 1)
                action[3] = 0.0
                return action

        if self.phase == 6:  # Stay closed
            return np.array([0, 0, 0, 0.0])

def make(task):
    return SawyerController()
