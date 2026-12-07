import numpy as np

class PushButtonController:
    def __init__(self):
        self.target_distance = 0.05
        self.close_threshold = 0.01
        self.open_threshold = 0.02
        self.close_effort = 0.5
        self.open_effort = -0.5
        self.move_speed = 0.1

    def reset(self):
        self.target_distance = 0.05
        self.close_threshold = 0.01
        self.open_threshold = 0.02
        self.close_effort = 0.5
        self.open_effort = -0.5
        self.move_speed = 0.1

    def act(self, obs):
        hand_xyz = obs[:3]
        goal_xyz = obs[36:39]

        # Calculate the distance to the goal
        distance = np.linalg.norm(hand_xyz - goal_xyz)

        # Determine the action based on the distance
        if distance < self.close_threshold:
            # Close the gripper
            return np.array([0, 0, 0, self.close_effort])
        elif distance > self.open_threshold:
            # Move towards the goal
            direction = (goal_xyz - hand_xyz) / distance
            return np.clip(self.move_speed * direction, -1, 1)
        else:
            # Open the gripper
            return np.array([0, 0, 0, self.open_effort])

def make(task):
    return PushButtonController()
