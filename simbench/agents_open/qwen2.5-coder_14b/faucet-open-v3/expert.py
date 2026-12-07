import numpy as np

class FaucetController:
    def __init__(self):
        self.target_position = np.array([0.179, 0.821, 0.125])
        self.target_tolerance = 0.02
        self.gripper_opening = 1.0
        self.gripper_closing_speed = 0.1
        self.gripper_opening_speed = 0.1
        self.step_count = 0

    def reset(self):
        self.step_count = 0

    def act(self, obs):
        self.step_count += 1

        # Extract relevant information from the observation
        hand_position = obs[:3]
        hand_opening = obs[3]
        object1_position = obs[4:7]
        object1_quaternion = obs[7:11]
        object2_position = obs[11:18]
        goal_position = obs[36:39]

        # Calculate the direction to the goal
        direction_to_goal = self.target_position - hand_position
        direction_to_goal = direction_to_goal / np.linalg.norm(direction_to_goal)

        # Calculate the action for moving the hand
        hand_action = np.clip(10.0 * direction_to_goal, -1, 1)

        # Calculate the action for the gripper
        if hand_opening > 0.5:
            # If the gripper is open, close it
            gripper_action = -self.gripper_closing_speed
        else:
            # If the gripper is closed, move the hand towards the goal
            gripper_action = 0.0

        # Return the action as a numpy array
        return np.array([hand_action[0], hand_action[1], hand_action[2], gripper_action])

def make(task):
    return FaucetController()
