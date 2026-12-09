import numpy as np

class SawyerController:
    def __init__(self):
        self.goal = None

    def reset(self):
        self.goal = None

    def act(self, obs):
        if self.goal is None:
            self.goal = obs[36:39]

        hand_position = obs[0:3]
        goal_position = self.goal

        # Calculate the direction and distance to the goal
        direction = goal_position - hand_position
        distance = np.linalg.norm(direction)

        # Move the gripper towards the goal
        action_xyz = np.clip(10.0 * direction, -1, 1)

        # Open the gripper
        action_finger = -1.0

        return np.array([action_xyz[0], action_xyz[1], action_xyz[2], action_finger])

def make(task):
    return SawyerController()
