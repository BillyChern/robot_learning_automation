import numpy as np

class SawyerController:
    def __init__(self):
        self.goal = None
        self.target_height = 0.15  # Height above the table to move the object
        self.target_distance = 0.1  # Distance to move the object from its initial position
        self.action = np.zeros(4)
        self.stage = 0  # Stage of the task: 0 - move to object, 1 - pick up object, 2 - move to goal

    def reset(self):
        self.goal = None
        self.stage = 0
        self.action = np.zeros(4)

    def act(self, obs):
        if self.goal is None:
            self.goal = obs[36:39]  # Set the goal from the observation

        hand_pos = obs[:3]
        object1_pos = obs[4:7]
        object1_quat = obs[7:11]
        object2_pos = obs[11:14]
        object2_quat = obs[14:18]

        # If object2 is present, use its position as the target
        if np.any(object2_pos != 0):
            target_pos = object2_pos
        else:
            target_pos = object1_pos

        # Calculate the direction vector to the target
        direction = target_pos - hand_pos

        # Calculate the distance to the target
        distance = np.linalg.norm(direction)

        if self.stage == 0:  # Move to the object
            if distance > 0.05:
                self.action[:3] = np.clip(10.0 * direction / distance, -1, 1)
            else:
                self.stage = 1  # Move to the next stage
                self.action[:3] = np.zeros(3)

            # Open the gripper if it's not already open
            if obs[3] < 0.99:
                self.action[3] = 1.0
            else:
                self.action[3] = 0.0

        elif self.stage == 1:  # Pick up the object
            if hand_pos[2] < self.target_height:
                self.action[2] = 1.0  # Move up
            else:
                self.stage = 2  # Move to the next stage
                self.action[2] = 0.0

            # Close the gripper to pick up the object
            if obs[3] > 0.01:
                self.action[3] = -1.0
            else:
                self.action[3] = 0.0

        elif self.stage == 2:  # Move to the goal
            direction = self.goal - hand_pos
            distance = np.linalg.norm(direction)

            if distance > 0.05:
                self.action[:3] = np.clip(10.0 * direction / distance, -1, 1)
            else:
                self.action[:3] = np.zeros(3)

            # Open the gripper to place the object
            if obs[3] < 0.99:
                self.action[3] = 1.0
            else:
                self.action[3] = 0.0

        return self.action

def make(task):
    return SawyerController()
