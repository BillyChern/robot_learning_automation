import numpy as np

class PushToGoalController:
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

        # Calculate the direction to the goal
        direction_to_goal = goal_pos - object1_pos
        direction_to_goal /= np.linalg.norm(direction_to_goal)

        # Move the hand towards the object
        hand_to_object = object1_pos - hand_pos
        hand_to_object /= np.linalg.norm(hand_to_object)

        # Calculate the action
        action = 10.0 * (object1_pos - hand_pos)
        action = np.clip(action, -1, 1)

        # Close the gripper if the hand is close to the object
        if np.linalg.norm(hand_to_object) < 0.05:
            action[3] = -1.0  # Close the gripper

        # Check if the goal is reached
        if np.linalg.norm(object1_pos - goal_pos) < 0.05:
            self.goal_reached = True

        self.step_count += 1
        if self.step_count >= 500:
            self.goal_reached = True

        return action

def make(task):
    return PushToGoalController()
