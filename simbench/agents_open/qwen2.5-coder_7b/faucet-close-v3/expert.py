import numpy as np

class FaucetController:
    def __init__(self):
        self.target_position = np.array([-0.166, 0.821, 0.125])
        self.close_threshold = 0.05
        self.close_effort = -0.5
        self.open_effort = 0.5
        self.close_count = 0
        self.open_count = 0
        self.last_gripper_opening = 1.0

    def reset(self):
        self.close_count = 0
        self.open_count = 0
        self.last_gripper_opening = 1.0

    def act(self, obs):
        hand_pos = obs[:3]
        gripper_opening = obs[3]
        goal_pos = obs[36:]

        # Move towards the goal position
        action = np.clip(10.0 * (self.target_position - hand_pos), -1, 1)

        # Close the gripper if it's not already closed
        if gripper_opening > 0.5 and np.linalg.norm(hand_pos - goal_pos) < self.close_threshold:
            action[3] = self.close_effort
            self.close_count += 1
        else:
            action[3] = self.open_effort
            self.open_count += 1

        # Ensure the gripper opening is within bounds
        action[3] = np.clip(action[3], -1, 1)

        # Update the last gripper opening
        self.last_gripper_opening = gripper_opening

        return action

def make(task):
    return FaucetController()
