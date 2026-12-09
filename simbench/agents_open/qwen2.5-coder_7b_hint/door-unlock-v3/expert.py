import numpy as np

class DoorUnlockController:
    def __init__(self):
        self.phase = 0
        self.lock_start = None

    def reset(self):
        self.phase = 0
        self.lock_start = None
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand = obs[:3]
        lock = obs[4:7]
        goal = obs[36:39]

        if self.phase == 0:
            # Move to the lock and slightly below it
            target = lock + np.array([-0.05, -0.02, 0.0])
            action = np.clip(10.0 * (target - hand), -1, 1)
            if np.linalg.norm(target - hand) < 0.01:
                self.phase = 1
                self.lock_start = lock
            return np.array([action[0], action[1], action[2], 0.0])

        elif self.phase == 1:
            # Push the lock to the goal position
            target = self.lock_start + np.array([0.12, -0.02, 0.0])
            action = np.clip(10.0 * (target - hand), -1, 1)
            if np.linalg.norm(target - hand) < 0.01:
                self.phase = 2
            return np.array([action[0], action[1], action[2], 0.0])

        elif self.phase == 2:
            # Move the hand to the goal position
            action = np.clip(10.0 * (goal - hand), -1, 1)
            return np.array([action[0], action[1], action[2], 0.0])

        else:
            return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return DoorUnlockController()
