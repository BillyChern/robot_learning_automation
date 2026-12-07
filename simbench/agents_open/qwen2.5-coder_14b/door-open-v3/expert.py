import numpy as np

class DoorOpener:
    def __init__(self):
        self.goal_reached = False
        self.step_count = 0

    def reset(self):
        self.goal_reached = False
        self.step_count = 0

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        object1_pos = obs[4:7]
        goal_pos = obs[36:39]

        # Calculate the direction to the goal
        direction_to_goal = goal_pos - hand_pos

        # Move towards the goal
        action = np.clip(10.0 * direction_to_goal, -1, 1)

        # If the hand is close to the goal, open the door
        if np.linalg.norm(direction_to_goal) < 0.05 and not self.goal_reached:
            action[3] = -1.0  # Close the gripper
            self.goal_reached = True
        else:
            action[3] = 0.0  # Keep the gripper open

        self.step_count += 1
        if self.step_count >= 500:
            self.reset()

        return action

def make(task):
    return DoorOpener()
