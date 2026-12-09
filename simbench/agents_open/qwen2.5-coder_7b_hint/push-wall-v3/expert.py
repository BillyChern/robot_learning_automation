import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.goal_reached = False
        self.goal_xyz = None

    def reset(self, obs):
        self.phase = 0
        self.goal_reached = False
        self.goal_xyz = obs[36:39]
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[0:3]
        puck_xyz = obs[4:7]
        goal_xyz = self.goal_xyz

        if not self.goal_reached:
            if self.phase == 0:
                # Open gripper
                action = np.array([0.0, 0.0, 0.0, 1.0])
                if hand_xyz[2] > 0.1:
                    self.phase = 1
            elif self.phase == 1:
                # Move hand to puck + 0.12 z
                action = np.clip(10.0 * (puck_xyz + np.array([0.0, 0.0, 0.12]) - hand_xyz), -1, 1)
                if np.linalg.norm(puck_xyz + np.array([0.0, 0.0, 0.12]) - hand_xyz) < 0.01:
                    self.phase = 2
            elif self.phase == 2:
                # Descend (stops near 0.05)
                action = np.array([0.0, 0.0, -1.0, 0.0])
                if hand_xyz[2] < 0.05:
                    self.phase = 3
            elif self.phase == 3:
                # Close gripper
                action = np.array([0.0, 0.0, 0.0, -1.0])
                if hand_xyz[2] < 0.05:
                    self.phase = 4
            elif self.phase == 4:
                # Lift to z 0.25
                action = np.array([0.0, 0.0, 1.0, 0.0])
                if hand_xyz[2] > 0.25:
                    self.phase = 5
            elif self.phase == 5:
                # Move xy to goal at z 0.25
                action = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)
                if np.linalg.norm(goal_xyz - hand_xyz) < 0.01:
                    self.phase = 6
            elif self.phase == 6:
                # Descend to goal + 0.01 z
                action = np.array([0.0, 0.0, -1.0, 0.0])
                if hand_xyz[2] < goal_xyz[2] + 0.01:
                    self.phase = 7
            elif self.phase == 7:
                # Stay closed
                action = np.array([0.0, 0.0, 0.0, -1.0])
                if np.linalg.norm(puck_xyz - goal_xyz) < 0.07:
                    self.goal_reached = True
        else:
            action = np.array([0.0, 0.0, 0.0, 0.0])

        return action

def make(task):
    return SawyerController()
