import numpy as np

class PushMugController:
    def __init__(self):
        self.phase = 0
        self.close_steps = 0
        self.target_z = 0.05

    def reset(self):
        self.phase = 0
        self.close_steps = 0
        self.target_z = 0.05
        return np.zeros(4)

    def act(self, obs):
        hand = obs[:3]
        mug = obs[4:7]
        goal = obs[36:39]

        if self.phase == 0:
            # Open gripper
            action = np.array([0, 0, 0, -1])
            if obs[3] < 0.5:
                self.phase = 1
        elif self.phase == 1:
            # Move hand to mug + 0.12 z
            action = np.clip(10.0 * (mug + np.array([0, 0, 0.12]) - hand), -1, 1)
            if np.linalg.norm(mug + np.array([0, 0, 0.12]) - hand) < 0.01:
                self.phase = 2
        elif self.phase == 2:
            # Descend to mug z + 0.03
            action = np.clip(10.0 * (mug + np.array([0, 0, 0.03]) - hand), -1, 1)
            if np.linalg.norm(mug + np.array([0, 0, 0.03]) - hand) < 0.01:
                self.phase = 3
        elif self.phase == 3:
            # Close gripper
            action = np.array([0, 0, 0, 1])
            self.close_steps += 1
            if self.close_steps >= 15:
                self.phase = 4
        elif self.phase == 4:
            # Keep hand z 0.05-0.08
            action = np.clip(10.0 * (np.array([0, 0, self.target_z]) - hand), -1, 1)
            if np.abs(self.target_z - hand[2]) < 0.01:
                self.phase = 5
        elif self.phase == 5:
            # Move to goal xy
            action = np.clip(10.0 * (goal[:2] - hand[:2]), -1, 1)
            if np.linalg.norm(goal[:2] - hand[:2]) < 0.01:
                self.phase = 6
        elif self.phase == 6:
            # Stay closed
            action = np.array([0, 0, 0, 1])

        return action

def make(task):
    return PushMugController()
