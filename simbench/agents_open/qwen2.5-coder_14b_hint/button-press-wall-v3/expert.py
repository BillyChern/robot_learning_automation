import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.target_positions = []
        self.button_x = None
        self.button_y = None
        self.button_z = None
        self.goal_y = None

    def reset(self):
        self.phase = 0
        self.target_positions = []
        self.button_x = None
        self.button_y = None
        self.button_z = None
        self.goal_y = None

    def act(self, obs):
        if self.phase == 0:
            # Identify the button position
            self.button_x = obs[4]
            self.button_y = obs[5]
            self.button_z = obs[6]
            self.goal_y = obs[36 + 1]

            # Set the first target position: (button x, 0.45, 0.30)
            self.target_positions.append(np.array([self.button_x, 0.45, 0.30]))
            self.phase += 1

        if self.phase == 1:
            # Move to the first target position
            target = self.target_positions[0]
            action = self.calculate_action(obs, target)
            if np.linalg.norm(obs[:3] - target) < 0.01:
                self.phase += 1
            return action

        if self.phase == 2:
            # Set the second target position: (button x, button y - 0.04, 0.30)
            self.target_positions.append(np.array([self.button_x, self.button_y - 0.04, 0.30]))
            self.phase += 1

        if self.phase == 3:
            # Move to the second target position
            target = self.target_positions[1]
            action = self.calculate_action(obs, target)
            if np.linalg.norm(obs[:3] - target) < 0.01:
                self.phase += 1
            return action

        if self.phase == 4:
            # Set the third target position: (button x, button y - 0.04, button z)
            self.target_positions.append(np.array([self.button_x, self.button_y - 0.04, self.button_z]))
            self.phase += 1

        if self.phase == 5:
            # Move to the third target position
            target = self.target_positions[2]
            action = self.calculate_action(obs, target)
            if np.linalg.norm(obs[:3] - target) < 0.01:
                self.phase += 1
            return action

        if self.phase == 6:
            # Set the fourth target position: (button x, goal y + 0.03, button z)
            self.target_positions.append(np.array([self.button_x, self.goal_y + 0.03, self.button_z]))
            self.phase += 1

        if self.phase == 7:
            # Move to the fourth target position
            target = self.target_positions[3]
            action = self.calculate_action(obs, target)
            if np.linalg.norm(obs[:3] - target) < 0.01:
                self.phase += 1
            return action

        if self.phase == 8:
            # Close the gripper
            action = np.array([0, 0, 0, 1.0])
            if obs[3] < 0.01:
                self.phase += 1
            return action

        if self.phase == 9:
            # Hold the button for a few steps
            action = np.array([0, 0, 0, 1.0])
            self.phase += 1
            return action

        if self.phase == 10:
            # Open the gripper
            action = np.array([0, 0, 0, -1.0])
            if obs[3] > 0.99:
                self.phase += 1
            return action

        if self.phase == 11:
            # End the episode
            action = np.array([0, 0, 0, 0.0])
            return action

    def calculate_action(self, obs, target):
        direction = target - obs[:3]
        action = np.clip(10.0 * direction, -1, 1)
        return np.append(action, 0.0)

def make(task):
    return SawyerController()
