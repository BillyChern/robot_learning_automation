import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.steps = 0
        self.target_z = 0.12
        self.close_steps = 15
        self.hand_z = 0.06
        self.goal_z = 0.03

    def reset(self):
        self.phase = 0
        self.steps = 0

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        puck_pos = obs[4:7]
        goal_pos = obs[36:39]

        if self.phase == 0:  # Open gripper
            if hand_opening < 0.99:
                return np.array([0, 0, 0, 1])
            else:
                self.phase = 1
                self.steps = 0

        if self.phase == 1:  # Move hand to puck + 0.12 z
            target_pos = np.array([puck_pos[0], puck_pos[1], puck_pos[2] + self.target_z])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            if np.linalg.norm(target_pos - hand_pos) < 0.01:
                self.phase = 2
                self.steps = 0
            return np.array([action[0], action[1], action[2], 0])

        if self.phase == 2:  # Descend (stop near 0.05 z)
            target_pos = np.array([puck_pos[0], puck_pos[1], 0.05])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            if np.linalg.norm(target_pos - hand_pos) < 0.01:
                self.phase = 3
                self.steps = 0
            return np.array([action[0], action[1], action[2], 0])

        if self.phase == 3:  # Close gripper
            if self.steps < self.close_steps:
                self.steps += 1
                return np.array([0, 0, 0, -1])
            else:
                self.phase = 4
                self.steps = 0

        if self.phase == 4:  # Keep hand z about 0.06
            target_pos = np.array([puck_pos[0], puck_pos[1], self.hand_z])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            if np.linalg.norm(target_pos - hand_pos) < 0.01:
                self.phase = 5
                self.steps = 0
            return np.array([action[0], action[1], action[2], 0])

        if self.phase == 5:  # Move to goal xy
            target_pos = np.array([goal_pos[0], goal_pos[1], self.hand_z])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            if np.linalg.norm(target_pos[:2] - hand_pos[:2]) < 0.01:
                self.phase = 6
                self.steps = 0
            return np.array([action[0], action[1], action[2], 0])

        if self.phase == 6:  # Move hand to goal + 0.03 z
            target_pos = np.array([goal_pos[0], goal_pos[1], goal_pos[2] + self.goal_z])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            if np.linalg.norm(target_pos - hand_pos) < 0.01:
                self.phase = 7
                self.steps = 0
            return np.array([action[0], action[1], action[2], 0])

        if self.phase == 7:  # Stay closed
            return np.array([0, 0, 0, 0])

def make(task):
    return SawyerController()
