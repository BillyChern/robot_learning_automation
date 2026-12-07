import numpy as np

class SawyerController:
    def __init__(self):
        self.target_z = 0.172  # Target z-coordinate for the goal
        self.target_y = 0.692  # Target y-coordinate for the goal
        self.target_x = -0.08  # Target x-coordinate for the goal
        self.gripper_open = 1.0  # Initial gripper open state
        self.gripper_close = 0.0  # Gripper closed state
        self.gripper_threshold = 0.05  # Threshold to consider the gripper closed
        self.approach_distance = 0.1  # Distance to approach the handle before pulling

    def reset(self):
        pass

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        # Calculate the direction vector from the hand to the goal
        direction_vector = goal_xyz - hand_xyz

        # Normalize the direction vector
        direction_vector /= np.linalg.norm(direction_vector)

        # Calculate the action for moving the hand towards the goal
        action = 10.0 * direction_vector
        action = np.clip(action, -1, 1)

        # Check if the hand is close to the goal
        if np.linalg.norm(hand_xyz - goal_xyz) < self.approach_distance:
            # If the hand is close to the goal, start pulling the handle
            action[2] = 0.5  # Move the hand upwards

            # Check if the gripper is open
            if hand_opening > self.gripper_threshold:
                # Close the gripper
                action[3] = -1.0
            else:
                # If the gripper is closed, keep pulling
                action[3] = 0.0

        return action

def make(task):
    return SawyerController()
