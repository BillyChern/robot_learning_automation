import numpy as np

class SawyerController:
    def __init__(self):
        self.goal_reached = False
        self.step_count = 0

    def reset(self):
        self.goal_reached = False
        self.step_count = 0

    def act(self, obs):
        if self.goal_reached:
            return np.array([0.0, 0.0, 0.0, 0.0])

        hand_pos = obs[:3]
        goal_pos = obs[36:39]

        # Calculate the direction vector to the goal
        direction = goal_pos - hand_pos

        # Calculate the distance to the goal
        distance = np.linalg.norm(direction)

        # Define a threshold for considering the goal reached
        threshold = 0.01

        if distance < threshold:
            self.goal_reached = True
            return np.array([0.0, 0.0, 0.0, 0.0])

        # Calculate the action based on the direction vector
        action = np.clip(10.0 * direction, -1, 1)

        # Open the gripper if it's not already open
        if obs[3] < 1.0:
            action[3] = 1.0

        self.step_count += 1

        return action

def make(task):
    return SawyerController()
