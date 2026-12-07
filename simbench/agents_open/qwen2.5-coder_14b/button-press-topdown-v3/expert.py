import numpy as np

class ButtonPressController:
    def __init__(self):
        self.goal_z = 0.215  # z-coordinate of the button
        self.target_height = 0.01  # height above the button to press
        self.target_opening = 0.0  # fully closed gripper
        self.approach_distance = 0.1  # distance to approach the button

    def reset(self):
        pass

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        # Calculate the direction vector to the goal
        direction = goal_xyz - hand_xyz
        direction /= np.linalg.norm(direction)

        # Calculate the desired position above the button
        target_xyz = np.array([goal_xyz[0], goal_xyz[1], self.goal_z + self.target_height])

        # Calculate the movement vector
        movement = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)

        # Calculate the finger effort
        finger_effort = np.clip(10.0 * (self.target_opening - hand_opening), -1, 1)

        # If the hand is above the button, start pressing
        if hand_xyz[2] > self.goal_z + self.approach_distance:
            movement[2] = np.clip(10.0 * (self.goal_z + self.approach_distance - hand_xyz[2]), -1, 1)
            finger_effort = 1.0  # Open the gripper to approach the button

        return np.array([movement[0], movement[1], movement[2], finger_effort])

def make(task):
    return ButtonPressController()
