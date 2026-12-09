import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 'open'
        self.step_count = 0
        self.goal_reached = False

    def reset(self):
        self.phase = 'open'
        self.step_count = 0
        self.goal_reached = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if not self.goal_reached:
            if self.phase == 'open':
                action = np.array([0.0, 0.0, 0.1, 0.0])  # Move up slightly
                if hand_xyz[2] > 0.15:
                    self.phase = 'hand to puck'
                    self.step_count = 0
            elif self.phase == 'hand to puck':
                action = np.array([0.0, 0.0, 0.0, 0.0])  # Stop moving
                if hand_xyz[2] < 0.05:
                    self.phase = 'descend'
                    self.step_count = 0
            elif self.phase == 'descend':
                action = np.array([0.0, 0.0, -0.1, 0.0])  # Move down slightly
                if hand_xyz[2] < 0.05:
                    self.phase = 'close'
                    self.step_count = 0
            elif self.phase == 'close':
                action = np.array([0.0, 0.0, 0.0, -1.0])  # Close gripper
                if self.step_count >= 15:
                    self.phase = 'lift'
                    self.step_count = 0
            elif self.phase == 'lift':
                action = np.array([0.0, 0.0, 0.1, 0.0])  # Move up slightly
                if hand_xyz[2] > 0.20:
                    self.phase = 'move to goal'
                    self.step_count = 0
            elif self.phase == 'move to goal':
                action = np.array([0.0, 0.0, 0.0, 0.0])  # Stop moving
                if hand_xyz[2] < goal_xyz[2] + 0.02:
                    self.phase = 'stay closed'
                    self.step_count = 0
            elif self.phase == 'stay closed':
                action = np.array([0.0, 0.0, 0.0, -1.0])  # Stay closed
                if np.linalg.norm(hand_xyz - goal_xyz) < 0.07:
                    self.goal_reached = True
                    action = np.array([0.0, 0.0, 0.0, 0.0])  # Stop moving
        else:
            action = np.array([0.0, 0.0, 0.0, 0.0])  # Stop moving

        self.step_count += 1
        return action

def make(task):
    return SawyerController()
