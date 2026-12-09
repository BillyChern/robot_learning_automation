import numpy as np

class SawyerHammerNailController:
    def __init__(self):
        self.phase = 0
        self.steps = 0
        self.goal_xyz = np.array([0.24, 0.74, 0.11])
        self.nail_xyz = np.array([0.24, 0.64, 0.11])
        self.hammer_head_xyz = np.array([0.009 + 0.16, 0.442, 0.0])
        self.target_xyz = np.zeros(3)
        self.open_gripper = True

    def reset(self):
        self.phase = 0
        self.steps = 0
        self.open_gripper = True
        return np.array([0.0, 0.0, 0.0, 1.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        hammer_head_xyz = obs[4:7] + np.array([0.16, 0.0, 0.0])
        nail_xyz = obs[11:14]

        if self.phase == 0:  # Open gripper
            if hand_opening < 0.99:
                return np.array([0.0, 0.0, 0.0, 1.0])
            else:
                self.phase = 1
                self.steps = 0
                self.target_xyz = hammer_head_xyz + np.array([0.0, 0.0, 0.12])
                self.open_gripper = False

        if self.phase == 1:  # Move hand to hammer head + 0.12 z
            if np.linalg.norm(hand_xyz - self.target_xyz) > 0.01:
                action = np.clip(10.0 * (self.target_xyz - hand_xyz), -1, 1)
                return np.array([action[0], action[1], action[2], 0.0])
            else:
                self.phase = 2
                self.steps = 0

        if self.phase == 2:  # Descend (stops near 0.05)
            if hand_xyz[2] > 0.05:
                action = np.array([0.0, 0.0, -1.0, 0.0])
                return action
            else:
                self.phase = 3
                self.steps = 0

        if self.phase == 3:  # Close gripper
            if self.steps < 15:
                return np.array([0.0, 0.0, 0.0, -1.0])
            else:
                self.phase = 4
                self.steps = 0
                self.target_xyz = np.array([hammer_head_xyz[0], hammer_head_xyz[1], 0.12])

        if self.phase == 4:  # Lift to z 0.12
            if np.linalg.norm(hand_xyz - self.target_xyz) > 0.01:
                action = np.clip(10.0 * (self.target_xyz - hand_xyz), -1, 1)
                return np.array([action[0], action[1], action[2], 0.0])
            else:
                self.phase = 5
                self.steps = 0
                self.target_xyz = np.array([nail_xyz[0] - 0.16, nail_xyz[1] - 0.15, 0.12])

        if self.phase == 5:  # Move to (nail x - 0.16, nail y - 0.15, 0.12)
            if np.linalg.norm(hand_xyz - self.target_xyz) > 0.01:
                action = np.clip(10.0 * (self.target_xyz - hand_xyz), -1, 1)
                return np.array([action[0], action[1], action[2], 0.0])
            else:
                self.phase = 6
                self.steps = 0

        if self.phase == 6:  # Push to (nail x - 0.16, nail y + 0.12, 0.12) for 100 steps
            if self.steps < 100:
                self.target_xyz = np.array([nail_xyz[0] - 0.16, nail_xyz[1] + 0.12, 0.12])
                action = np.clip(10.0 * (self.target_xyz - hand_xyz), -1, 1)
                return np.array([action[0], action[1], action[2], 0.0])
            else:
                self.phase = 7

        if self.phase == 7:  # Done
            return np.array([0.0, 0.0, 0.0, 0.0])

        self.steps += 1
        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return SawyerHammerNailController()
