import numpy as np

class DoorController:
    def __init__(self):
        self.target_position = np.array([0.254, 0.692, 0.15])
        self.target_tolerance = 0.05
        self.gripper_closed = False
        self.steps_since_last_action = 0

    def reset(self):
        self.gripper_closed = False
        self.steps_since_last_action = 0

    def act(self, obs):
        hand_position = obs[:3]
        hand_opening = obs[3]
        object1_position = obs[4:7]
        goal_position = obs[36:39]

        # Calculate the direction to the goal
        direction_to_goal = goal_position - hand_position
        distance_to_goal = np.linalg.norm(direction_to_goal)

        # Move towards the goal
        action = np.clip(10.0 * direction_to_goal, -1, 1)

        # Check if the hand is close enough to the goal
        if distance_to_goal < self.target_tolerance:
            # If the hand is close enough, close the gripper
            if not self.gripper_closed:
                action[3] = -1.0  # Close the gripper
                self.gripper_closed = True
        else:
            # If the hand is not close enough, keep moving towards the goal
            action[3] = 0.0  # Keep the gripper open

        # Limit the frequency of actions to avoid oscillations
        self.steps_since_last_action += 1
        if self.steps_since_last_action < 10:
            action = np.zeros(4)

        return action

def make(task):
    return DoorController()
