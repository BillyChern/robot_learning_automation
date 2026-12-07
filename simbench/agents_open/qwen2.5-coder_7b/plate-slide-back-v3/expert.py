import numpy as np

def make(task):
    class Controller:
        def __init__(self):
            self.goal = np.array([0.014, 0.6, 0.015])  # Initial goal position
            self.threshold = 0.01  # Distance threshold for success

        def reset(self):
            self.goal = np.array([0.014, 0.6, 0.015])  # Reset goal position
            return np.array([0.0, 0.0, 0.0, 0.0])  # No action on reset

        def act(self, obs):
            hand = obs[:3]
            goal = self.goal
            action = np.clip(10.0 * (goal - hand), -1, 1)
            return action

    return Controller()
