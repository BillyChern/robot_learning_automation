import numpy as np

class NutLifter:
    def __init__(self):
        self.target_distance = 0.05
        self.close_threshold = 0.01
        self.open_threshold = 0.05
        self.close_effort = 0.5
        self.open_effort = -0.5
        self.move_speed = 0.1

    def reset(self):
        self.target_distance = 0.05
        self.close_threshold = 0.01
        self.open_threshold = 0.05
        self.close_effort = 0.5
        self.open_effort = -0.5
        self.move_speed = 0.1
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        object_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        # Calculate the distance to the goal
        distance_to_goal = np.linalg.norm(hand_xyz - goal_xyz)

        # Determine the action based on the distance and object position
        if distance_to_goal < self.close_threshold:
            # Close the gripper
            action = np.array([0.0, 0.0, 0.0, self.close_effort])
        elif np.linalg.norm(hand_xyz - object_xyz) < self.open_threshold:
            # Open the gripper
            action = np.array([0.0, 0.0, 0.0, self.open_effort])
        else:
            # Move towards the goal
            direction = (goal_xyz - hand_xyz) / np.linalg.norm(goal_xyz - hand_xyz)
            action = np.clip(direction * self.move_speed, -1, 1)

        return action

def make(task):
    return NutLifter()
