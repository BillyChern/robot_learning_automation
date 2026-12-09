import numpy as np

class LeverPullController:
    def __init__(self):
        self.phase = 0
        self.target = None
        self.step_count = 0

    def reset(self):
        self.phase = 0
        self.target = None
        self.step_count = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand = obs[:3]
        lever_tip = obs[4:7]
        goal = obs[36:39]

        if self.phase == 0:
            # Move hand to below and in front of the lever tip
            target = lever_tip + np.array([0, -0.10, -0.08])
            action = np.clip(10.0 * (target - hand), -1, 1)
            if np.linalg.norm(target - hand) < 0.01:
                self.phase = 1
                self.target = lever_tip + np.array([0, 0, -0.08])
        elif self.phase == 1:
            # Move hand under the lever tip
            action = np.clip(10.0 * (self.target - hand), -1, 1)
            if np.linalg.norm(self.target - hand) < 0.01:
                self.phase = 2
                self.target = goal + np.array([0, 0, -0.05])
        elif self.phase == 2:
            # Drive hand to goal
            action = np.clip(10.0 * (self.target - hand), -1, 1)
            self.step_count += 1
            if self.step_count >= 150:
                self.phase = 3
        elif self.phase == 3:
            # Lift the lever tip along its arc
            action = np.array([0, 0, 0, 1.0])  # Close the gripper to lift the lever

        return action

def make(task):
    return LeverPullController()
