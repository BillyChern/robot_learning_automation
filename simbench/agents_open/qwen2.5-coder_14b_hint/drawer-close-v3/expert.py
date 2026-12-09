import numpy as np

class DrawerCloserController:
    def __init__(self):
        self.phase = 0
        self.target_position = None
        self.goal_position = None
        self.object_position = None
        self.hand_position = None

    def reset(self):
        self.phase = 0
        self.target_position = None
        self.goal_position = None
        self.object_position = None
        self.hand_position = None

    def act(self, obs):
        self.hand_position = obs[:3]
        self.object_position = obs[4:7]
        self.goal_position = obs[36:39]

        if self.phase == 0:
            # Move hand to object position + (0, -0.06, +0.10)
            self.target_position = self.object_position + np.array([0, -0.06, 0.10])
            self.phase = 1

        elif self.phase == 1:
            # Move hand to object position + (0, -0.06, 0)
            if np.linalg.norm(self.hand_position - self.target_position) < 0.01:
                self.target_position = self.object_position + np.array([0, -0.06, 0])
                self.phase = 2

        elif self.phase == 2:
            # Push in +y to goal y + 0.05 keeping x and z
            if np.linalg.norm(self.hand_position - self.target_position) < 0.01:
                self.target_position = np.array([self.object_position[0], self.goal_position[1] + 0.05, self.object_position[2]])
                self.phase = 3

        elif self.phase == 3:
            # Keep pushing until the object is within about 0.055 m of the goal
            if np.linalg.norm(self.object_position - self.goal_position) < 0.055:
                return np.array([0, 0, 0, 0])  # No action, success

            # Continue pushing
            self.target_position = np.array([self.object_position[0], self.goal_position[1] + 0.05, self.object_position[2]])

        # Calculate action
        action = np.clip(10.0 * (self.target_position - self.hand_position), -1, 1)
        action = np.append(action, -1.0)  # Close the gripper

        return action

def make(task):
    return DrawerCloserController()
