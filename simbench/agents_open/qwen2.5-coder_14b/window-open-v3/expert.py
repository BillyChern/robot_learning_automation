import numpy as np

class WindowOpener:
    def __init__(self):
        self.target_position = np.array([0.2, 0.8, 0.16])
        self.target_tolerance = 0.05
        self.gripper_closed = False
        self.steps_since_grasp = 0

    def reset(self):
        self.gripper_closed = False
        self.steps_since_grasp = 0

    def act(self, obs):
        hand_position = obs[:3]
        hand_opening = obs[3]
        object1_position = obs[4:7]
        goal_position = obs[36:39]

        # Calculate the direction to the goal
        direction_to_goal = self.target_position - hand_position
        direction_to_goal = np.clip(10.0 * direction_to_goal, -1, 1)

        # Check if the object is close to the goal
        if np.linalg.norm(object1_position - self.target_position) < self.target_tolerance:
            if not self.gripper_closed:
                # Close the gripper if it's not already closed
                return np.array([0, 0, 0, -1])
            else:
                # If the gripper is closed, move the hand back to the start position
                start_position = np.array([0.005, 0.4, 0.196])
                direction_to_start = start_position - hand_position
                direction_to_start = np.clip(10.0 * direction_to_start, -1, 1)
                return direction_to_start
        else:
            # Move the hand towards the goal
            return direction_to_goal

def make(task):
    return WindowOpener()
