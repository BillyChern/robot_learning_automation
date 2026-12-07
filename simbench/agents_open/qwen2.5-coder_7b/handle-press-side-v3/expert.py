import numpy as np

class SawyerController:
    def __init__(self):
        self.target_distance = 0.05
        self.target_effort = 0.5
        self.close_threshold = 0.01

    def reset(self):
        self.target_distance = 0.05
        self.target_effort = 0.5
        self.close_threshold = 0.01

    def act(self, obs):
        hand_xyz = obs[:3]
        object_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        # Calculate the direction vector from the hand to the object
        direction_to_object = object_xyz - hand_xyz
        distance_to_object = np.linalg.norm(direction_to_object)

        # Calculate the direction vector from the hand to the goal
        direction_to_goal = goal_xyz - hand_xyz
        distance_to_goal = np.linalg.norm(direction_to_goal)

        # Determine the action based on the distance to the object and goal
        if distance_to_object > self.target_distance:
            # Move towards the object
            action = np.clip(10.0 * direction_to_object / distance_to_object, -1, 1)
            action[3] = self.target_effort  # Close the gripper
        else:
            # Move towards the goal
            action = np.clip(10.0 * direction_to_goal / distance_to_goal, -1, 1)
            action[3] = self.target_effort  # Close the gripper

        # If the hand is close to the goal, open the gripper
        if distance_to_goal < self.close_threshold:
            action[3] = -self.target_effort  # Open the gripper

        return action

def make(task):
    return SawyerController()
