import numpy as np

class BasketballDunkController:
    def __init__(self):
        self.stage = 0
        self.target_height = 0.25
        self.target_radius = 0.1
        self.target_position = np.array([0, 0.8, 0.25])
        self.hand_position = np.array([0, 0, 0])
        self.object_position = np.array([0, 0, 0])
        self.object_grasped = False

    def reset(self):
        self.stage = 0
        self.object_grasped = False

    def act(self, obs):
        self.hand_position = obs[:3]
        self.object_position = obs[4:7]

        if self.stage == 0:
            # Move to the object
            target = self.object_position + np.array([0, 0, 0.05])
            action = self.move_to_target(target)
            if np.linalg.norm(self.hand_position - self.object_position) < 0.02:
                self.stage = 1
                action[3] = -1  # Close the gripper
            return action

        if self.stage == 1:
            # Grasp the object
            if obs[3] < 0.5:
                self.object_grasped = True
                self.stage = 2
            return np.array([0, 0, 0, -1])

        if self.stage == 2:
            # Lift the object
            target = np.array([0, 0.8, 0.25])
            action = self.move_to_target(target)
            if self.hand_position[2] > 0.2:
                self.stage = 3
            return action

        if self.stage == 3:
            # Move to the hoop
            target = np.array([0, 0.8, 0.25])
            action = self.move_to_target(target)
            if np.linalg.norm(self.hand_position - self.target_position) < 0.05:
                self.stage = 4
            return action

        if self.stage == 4:
            # Release the object
            action = np.array([0, 0, 0, 1])
            if obs[3] > 0.9:
                self.stage = 5
            return action

        if self.stage == 5:
            # Move away from the hoop
            target = np.array([0, 0.8, 0.1])
            action = self.move_to_target(target)
            if self.hand_position[2] < 0.15:
                self.stage = 0
            return action

    def move_to_target(self, target):
        direction = target - self.hand_position
        distance = np.linalg.norm(direction)
        if distance < 0.01:
            return np.array([0, 0, 0, 0])
        direction /= distance
        action = 10.0 * direction
        action = np.clip(action, -1, 1)
        return action

def make(task):
    return BasketballDunkController()
