import numpy as np

class SawyerController:
    def __init__(self):
        self.goal = None
        self.target_distance = 0.05  # Distance to move the plate sideways
        self.target_height = 0.015  # Height to place the plate
        self.target_x = -0.28  # Target x position for the plate
        self.target_y = 0.635  # Target y position for the plate
        self.target_z = 0.0  # Target z position for the plate
        self.step_count = 0

    def reset(self):
        self.step_count = 0

    def act(self, obs):
        self.step_count += 1

        # Extract relevant information from the observation
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        object1_quat = obs[7:11]
        object2_xyz = obs[11:18]
        goal_xyz = obs[36:39]

        # Set the goal position
        self.goal = np.array([self.target_x, self.target_y, self.target_z])

        # Calculate the direction vector from the hand to the goal
        direction = self.goal - hand_xyz

        # Normalize the direction vector
        direction = direction / np.linalg.norm(direction)

        # Calculate the action
        action = np.zeros(4)
        action[:3] = np.clip(10.0 * direction, -1, 1)

        # Open the gripper if it's not already open
        if hand_opening < 1.0:
            action[3] = 1.0
        else:
            # Close the gripper if the object is within a certain distance
            if np.linalg.norm(object1_xyz - hand_xyz) < 0.05:
                action[3] = -1.0

        return action

def make(task):
    return SawyerController()
