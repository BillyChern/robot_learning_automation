import numpy as np

class PushPuckController:
    def __init__(self):
        self.phase = 0
        self.opening = 1.0
        self.grasp_z = 0.05
        self.close_steps = 15
        self.close_count = 0
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.opening = 1.0
        self.close_count = 0
        self.goal_reached = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        puck_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if not self.goal_reached:
            if self.phase == 0:
                # Open gripper
                action = np.array([0.0, 0.0, 0.0, -1.0])
                if obs[3] < 0.95:
                    self.phase = 1
            elif self.phase == 1:
                # Move hand to puck + 0.12 z
                action = np.clip(10.0 * (puck_xyz + np.array([0.0, 0.0, 0.12]) - hand_xyz), -1, 1)
                if np.linalg.norm(puck_xyz + np.array([0.0, 0.0, 0.12]) - hand_xyz) < 0.01:
                    self.phase = 2
            elif self.phase == 2:
                # Descend to z = 0.05
                action = np.array([0.0, 0.0, -1.0, 0.0])
                if hand_xyz[2] < 0.06:
                    self.phase = 3
            elif self.phase == 3:
                # Close gripper
                action = np.array([0.0, 0.0, 0.0, 1.0])
                self.close_count += 1
                if self.close_count >= self.close_steps:
                    self.phase = 4
            elif self.phase == 4:
                # Keep hand z = 0.05
                action = np.array([0.0, 0.0, 0.0, 1.0])
                if np.linalg.norm(puck_xyz - hand_xyz) < 0.07:
                    self.goal_reached = True
            elif self.phase == 5:
                # Move to goal xy
                action = np.clip(10.0 * (goal_xyz[:2] - hand_xyz[:2]), -1, 1)
                if np.linalg.norm(goal_xyz[:2] - hand_xyz[:2]) < 0.01:
                    action = np.array([0.0, 0.0, 0.0, 1.0])
            else:
                # Stay closed
                action = np.array([0.0, 0.0, 0.0, 1.0])
        else:
            action = np.array([0.0, 0.0, 0.0, 1.0])

        return action

def make(task):
    return PushPuckController()
