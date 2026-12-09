import numpy as np

class LeverPullController:
    def __init__(self):
        self.phase = 0
        self.steps = 0

    def reset(self):
        self.phase = 0
        self.steps = 0

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        lever_pos = obs[4:7]
        goal_pos = obs[36:39]

        if self.phase == 0:
            # Move hand to below and in front of the lever tip
            target_pos = lever_pos + np.array([0, -0.10, -0.08])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            if np.linalg.norm(hand_pos - target_pos) < 0.01:
                self.phase = 1
        elif self.phase == 1:
            # Move hand under the lever tip
            target_pos = lever_pos + np.array([0, 0, -0.08])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            if np.linalg.norm(hand_pos - target_pos) < 0.01:
                self.phase = 2
                self.steps = 0
        elif self.phase == 2:
            # Drive hand to goal position
            target_pos = goal_pos + np.array([0, 0, -0.05])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            self.steps += 1
            if self.steps >= 150:
                self.phase = 3
        elif self.phase == 3:
            # Hold the lever in place
            action = np.array([0, 0, 0, 0])

        # Keep the gripper open
        action = np.append(action, -1.0)

        return action

def make(task):
    return LeverPullController()
