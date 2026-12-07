import numpy as np

class SawyerController:
    def __init__(self):
        self.goal_reached = False
        self.step_count = 0

    def reset(self):
        self.goal_reached = False
        self.step_count = 0

    def act(self, obs):
        hand_pos = obs[:3]
        goal_pos = obs[36:39]
        gripper_opening = obs[3]

        # Calculate the direction to the goal
        direction_to_goal = goal_pos - hand_pos

        # Move towards the goal
        action = np.clip(10.0 * direction_to_goal, -1, 1)

        # Open the gripper if it's not already open
        if gripper_opening < 1.0:
            action = np.append(action, 1.0)
        else:
            action = np.append(action, 0.0)

        # Check if the goal is reached
        if np.linalg.norm(direction_to_goal) < 0.01:
            self.goal_reached = True

        # Limit the number of steps
        self.step_count += 1
        if self.step_count >= 500:
            self.goal_reached = True

        return action

def make(task):
    return SawyerController()
