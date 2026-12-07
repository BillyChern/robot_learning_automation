import numpy as np

class SawyerController:
    def __init__(self):
        self.target_z = 0.172  # z-coordinate of the goal
        self.target_x = 0.009  # x-coordinate of the goal
        self.target_y = 0.626  # y-coordinate of the goal
        self.gripper_opening = 1.0  # Initial gripper opening
        self.gripper_closing_threshold = 0.05  # Threshold to close the gripper
        self.gripper_closing_speed = 0.1  # Speed to close the gripper
        self.gripper_opening_speed = 0.1  # Speed to open the gripper
        self.gripper_closed = False  # Flag to check if the gripper is closed

    def reset(self):
        self.gripper_closed = False

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        # Calculate the direction vector to the goal
        direction = goal_xyz - hand_xyz

        # Calculate the distance to the goal
        distance = np.linalg.norm(direction)

        # Move towards the goal
        action = np.clip(10.0 * direction, -1, 1)

        # Check if the gripper should be closed
        if distance < self.gripper_closing_threshold and not self.gripper_closed:
            self.gripper_closed = True
            action[3] = -self.gripper_closing_speed  # Close the gripper
        else:
            action[3] = self.gripper_opening_speed  # Open the gripper

        return action

def make(task):
    return SawyerController()
