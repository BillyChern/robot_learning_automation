import numpy as np

def make(task):
    class Controller:
        def __init__(self):
            self.phase = 0
            self.goal = np.array(task.goal)
            self.goal_z = 0.30
            self.raise_hand_z = 0.30
            self.raise_hand_xy = np.array([self.goal[0], self.goal[1], self.raise_hand_z])
            self.move_to_goal_xy = np.array([self.goal[0], self.goal[1], self.raise_hand_z])
            self.move_to_goal_z = np.array([self.goal[0], self.goal[1], self.goal[2]])

        def reset(self):
            self.phase = 0
            return np.array([0.0, 0.0, 0.0, 0.0])

        def act(self, obs):
            hand = obs[:3]
            if self.phase == 0:
                # Raise the hand to z = 0.30
                dx = np.clip(10.0 * (self.raise_hand_xy[:2] - hand[:2]), -1, 1)
                dz = np.clip(10.0 * (self.raise_hand_z - hand[2]), -1, 1)
                if abs(dz) < 0.01:
                    self.phase = 1
                return np.array([dx[0], dx[1], dz, 0.0])
            elif self.phase == 1:
                # Move to the goal at z = 0.30
                dx = np.clip(10.0 * (self.move_to_goal_xy[:2] - hand[:2]), -1, 1)
                dz = np.clip(10.0 * (self.raise_hand_z - hand[2]), -1, 1)
                if abs(dx).max() < 0.01 and abs(dz) < 0.01:
                    self.phase = 2
                return np.array([dx[0], dx[1], dz, 0.0])
            elif self.phase == 2:
                # Move straight to the goal
                dx = np.clip(10.0 * (self.move_to_goal_z[:2] - hand[:2]), -1, 1)
                dz = np.clip(10.0 * (self.move_to_goal_z[2] - hand[2]), -1, 1)
                if abs(dx).max() < 0.01 and abs(dz) < 0.01:
                    return np.array([0.0, 0.0, 0.0, 0.0])  # Stop
                return np.array([dx[0], dx[1], dz, 0.0])

    return Controller()
