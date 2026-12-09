import numpy as np

class ButtonPressController:
    def __init__(self):
        self.phase = 0
        self.target_pos = None
        self.button_pos = None
        self.goal_pos = None

    def reset(self):
        self.phase = 0
        self.target_pos = None
        self.button_pos = None
        self.goal_pos = None

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        button_pos = obs[4:7]
        goal_pos = obs[36:39]

        if self.phase == 0:
            # Move hand to button position + (0, -0.10, 0)
            self.button_pos = button_pos
            self.target_pos = np.array([button_pos[0], button_pos[1] - 0.10, button_pos[2]])
            self.phase = 1

        if self.phase == 1:
            # Check if hand is close to the target position
            if np.linalg.norm(hand_pos - self.target_pos) < 0.02:
                # Move hand to (button x, goal y + 0.03, button z)
                self.target_pos = np.array([button_pos[0], goal_pos[1] + 0.03, button_pos[2]])
                self.phase = 2

        if self.phase == 2:
            # Check if hand is close to the target position
            if np.linalg.norm(hand_pos - self.target_pos) < 0.02:
                # Close the gripper
                return np.array([0, 0, 0, 1])

        # Calculate action to move hand towards the target position
        action = np.clip(10.0 * (self.target_pos - hand_pos), -1, 1)
        # Open the gripper if not in the final phase
        if self.phase != 2:
            action[3] = -1

        return action

def make(task):
    return ButtonPressController()
