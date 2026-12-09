import numpy as np

class UnlockDoorController:
    def __init__(self):
        self.phase = 0
        self.lock_start = None

    def reset(self):
        self.phase = 0
        self.lock_start = None

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        lock_pos = obs[4:7]
        goal_pos = obs[36:39]

        if self.phase == 0:
            # Move hand to lock position
            target_pos = lock_pos + np.array([-0.05, -0.02, 0])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action = np.append(action, 0)  # Keep gripper open
            if np.linalg.norm(hand_pos - target_pos) < 0.01:
                self.phase = 1
                self.lock_start = lock_pos
        elif self.phase == 1:
            # Push lock to goal position
            target_pos = self.lock_start + np.array([0.12, -0.02, 0])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action = np.append(action, 0)  # Keep gripper open
            if np.linalg.norm(lock_pos - goal_pos) < 0.02:
                self.phase = 2

        return action

def make(task):
    return UnlockDoorController()
