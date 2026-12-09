import numpy as np

class SweepController:
    def __init__(self):
        self.phase = 0
        self.opening = 1.0
        self.grasp_z = 0.06
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.opening = 1.0
        self.grasp_z = 0.06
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
                self.phase = 1
            elif self.phase == 1:
                # Move hand to puck + 0.12 z
                action = np.clip(10.0 * (puck_xyz + np.array([0.0, 0.0, 0.12]) - hand_xyz), -1, 1)
                if np.linalg.norm(puck_xyz + np.array([0.0, 0.0, 0.12]) - hand_xyz) < 0.01:
                    self.phase = 2
            elif self.phase == 2:
                # Descend to grasp z
                action = np.clip(10.0 * (np.array([0.0, 0.0, self.grasp_z]) - hand_xyz), -1, 1)
                if np.linalg.norm(np.array([0.0, 0.0, self.grasp_z]) - hand_xyz) < 0.01:
                    self.phase = 3
            elif self.phase == 3:
                # Close gripper
                action = np.array([0.0, 0.0, 0.0, 1.0])
                for _ in range(15):
                    action = np.array([0.0, 0.0, 0.0, 1.0])
                    self.phase = 4
            elif self.phase == 4:
                # Keep hand z about 0.06
                action = np.clip(10.0 * (np.array([0.0, 0.0, self.grasp_z]) - hand_xyz), -1, 1)
                if np.linalg.norm(np.array([0.0, 0.0, self.grasp_z]) - hand_xyz) < 0.01:
                    self.phase = 5
            elif self.phase == 5:
                # Move to goal xy
                action = np.clip(10.0 * (goal_xyz[:2] - hand_xyz[:2]), -1, 1)
                if np.linalg.norm(goal_xyz[:2] - hand_xyz[:2]) < 0.01:
                    self.phase = 6
            elif self.phase == 6:
                # Hand to goal + 0.03 z
                action = np.clip(10.0 * (goal_xyz + np.array([0.0, 0.0, 0.03]) - hand_xyz), -1, 1)
                if np.linalg.norm(goal_xyz + np.array([0.0, 0.0, 0.03]) - hand_xyz) < 0.01:
                    self.phase = 7
            elif self.phase == 7:
                # Stay closed
                action = np.array([0.0, 0.0, 0.0, 1.0])
                if np.linalg.norm(puck_xyz - goal_xyz) < 0.05:
                    self.goal_reached = True
        else:
            # Keep hand closed and at goal z
            action = np.array([0.0, 0.0, 0.0, 1.0])

        return action

def make(task):
    return SweepController()
