import numpy as np

class SawyerController:
    def __init__(self):
        self.target_z = 0.075  # Target z position for pressing the handle
        self.target_opening = 0.0  # Target gripper opening for pressing
        self.threshold_distance = 0.02  # Distance threshold to consider the handle pressed
        self.threshold_opening = 0.1  # Opening threshold to consider the gripper closed

    def reset(self):
        pass

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        # Calculate the direction vector from the hand to the goal
        direction = goal_xyz - hand_xyz

        # Calculate the distance to the goal
        distance_to_goal = np.linalg.norm(direction)

        # Calculate the action for moving the hand towards the goal
        action_xyz = np.clip(10.0 * direction, -1, 1)

        # Calculate the action for closing the gripper
        action_opening = np.clip(10.0 * (self.target_opening - hand_opening), -1, 1)

        # If the hand is close to the goal and the gripper is closed, stop moving
        if distance_to_goal < self.threshold_distance and abs(hand_opening - self.target_opening) < self.threshold_opening:
            action_xyz = np.zeros(3)

        return np.concatenate([action_xyz, [action_opening]])

def make(task):
    return SawyerController()
