import numpy as np

class SawyerPushController:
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
        object1_pos = obs[4:7]
        goal_pos = obs[36:39]

        # Move towards the object
        if np.linalg.norm(hand_pos - object1_pos) > 0.05:
            action = np.clip(10.0 * (object1_pos - hand_pos), -1, 1)
            action[2] = np.clip(10.0 * (0.02 - hand_pos[2]), -1, 1)  # Move up slightly
            return np.array([action[0], action[1], action[2], 0.0])

        # Grasp the object
        if obs[3] > 0.5:
            return np.array([0.0, 0.0, 0.0, -1.0])  # Close the gripper

        # Move the object towards the goal
        if np.linalg.norm(hand_pos - goal_pos) > 0.05:
            action = np.clip(10.0 * (goal_pos - hand_pos), -1, 1)
            action[2] = np.clip(10.0 * (0.02 - hand_pos[2]), -1, 1)  # Move up slightly
            return np.array([action[0], action[1], action[2], 0.0])

        # Release the object
        if obs[3] < 0.5:
            return np.array([0.0, 0.0, 0.0, 1.0])  # Open the gripper

        # Check if the goal is reached
        if np.linalg.norm(object1_pos - goal_pos) < 0.02:
            self.goal_reached = True

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return SawyerPushController()
