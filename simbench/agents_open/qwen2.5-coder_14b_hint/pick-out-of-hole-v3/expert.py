import numpy as np

class PuckPicker:
    def __init__(self):
        self.phase = 0
        self.steps = 0
        self.goal_z = 0.20
        self.close_steps = 15

    def reset(self):
        self.phase = 0
        self.steps = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        puck_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:  # Open gripper
            if hand_opening < 0.99:
                return np.array([0.0, 0.0, 0.0, 1.0])
            else:
                self.phase = 1
                self.steps = 0

        if self.phase == 1:  # Move hand to puck + 0.12 z
            target_xyz = np.array([puck_xyz[0], puck_xyz[1], puck_xyz[2] + 0.12])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 2
                self.steps = 0
            return np.append(action, 0.0)

        if self.phase == 2:  # Descend (hand stops near 0.05)
            if hand_xyz[2] > 0.05:
                action = np.clip(10.0 * (np.array([hand_xyz[0], hand_xyz[1], 0.05]) - hand_xyz), -1, 1)
                return np.append(action, 0.0)
            else:
                self.phase = 3
                self.steps = 0

        if self.phase == 3:  # Close gripper
            if self.steps < self.close_steps:
                return np.array([0.0, 0.0, 0.0, -1.0])
            else:
                self.phase = 4
                self.steps = 0

        if self.phase == 4:  # Lift straight up to z 0.20
            if hand_xyz[2] < self.goal_z:
                action = np.clip(10.0 * (np.array([hand_xyz[0], hand_xyz[1], self.goal_z]) - hand_xyz), -1, 1)
                return np.append(action, 0.0)
            else:
                self.phase = 5
                self.steps = 0

        if self.phase == 5:  # Move to goal + 0.02 z
            target_xyz = np.array([goal_xyz[0], goal_xyz[1], goal_xyz[2] + 0.02])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 6
                self.steps = 0
            return np.append(action, 0.0)

        if self.phase == 6:  # Stay closed
            return np.array([0.0, 0.0, 0.0, 0.0])

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return PuckPicker()
