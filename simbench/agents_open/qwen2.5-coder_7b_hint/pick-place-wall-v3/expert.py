import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 'open'
        self.step_count = 0
        self.target_z = 0.05
        self.goal_reached = False

    def reset(self):
        self.phase = 'open'
        self.step_count = 0
        self.target_z = 0.05
        self.goal_reached = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        puck_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 'open':
            action = np.array([0.0, 0.0, 0.1, 0.0])  # Open gripper
            self.phase = 'hand to puck + 0.12 z'
            return action

        if self.phase == 'hand to puck + 0.12 z':
            action = np.array([0.0, 0.0, 0.0, 0.0])  # Stop moving
            if np.linalg.norm(hand_xyz - puck_xyz) < 0.05:
                self.phase = 'descend'
                self.target_z = 0.05
            return action

        if self.phase == 'descend':
            action = np.array([0.0, 0.0, -0.1, 0.0])  # Move down
            if hand_xyz[2] < self.target_z:
                self.phase = 'close'
                self.step_count = 0
            return action

        if self.phase == 'close':
            action = np.array([0.0, 0.0, 0.0, -1.0])  # Close gripper
            self.step_count += 1
            if self.step_count >= 15:
                self.phase = 'lift straight up to z 0.30'
                self.target_z = 0.30
            return action

        if self.phase == 'lift straight up to z 0.30':
            action = np.array([0.0, 0.0, 0.1, 0.0])  # Move up
            if hand_xyz[2] > self.target_z:
                self.phase = 'move xy to goal at z 0.30'
                self.target_z = 0.30
            return action

        if self.phase == 'move xy to goal at z 0.30':
            action = np.array([0.0, 0.0, 0.0, 0.0])  # Stop moving
            if np.linalg.norm(hand_xyz[:2] - goal_xyz[:2]) < 0.05:
                self.phase = 'descend to goal + 0.02 z'
                self.target_z = goal_xyz[2] + 0.02
            return action

        if self.phase == 'descend to goal + 0.02 z':
            action = np.array([0.0, 0.0, -0.1, 0.0])  # Move down
            if hand_xyz[2] < self.target_z:
                self.phase = 'stay closed'
                self.goal_reached = True
            return action

        if self.phase == 'stay closed':
            action = np.array([0.0, 0.0, 0.0, -1.0])  # Stay closed
            return action

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return SawyerController()
