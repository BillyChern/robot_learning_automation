import numpy as np

class SawyerController:
    def __init__(self):
        self.stage = 0
        self.target_height = 0.15
        self.grasp_threshold = 0.05
        self.place_height = 0.15
        self.goal_position = np.array([0.12, 0.7, 0.0])
        self.object1_position = None
        self.object1_quaternion = None
        self.object2_position = None
        self.object2_quaternion = None
        self.gripper_open = True

    def reset(self):
        self.stage = 0
        self.gripper_open = True

    def act(self, obs):
        hand_position = obs[:3]
        gripper_opening = obs[3]
        object1_position = obs[4:7]
        object1_quaternion = obs[7:11]
        object2_position = obs[11:14]
        object2_quaternion = obs[14:18]

        if self.stage == 0:  # Move to object 1
            target_position = object1_position.copy()
            target_position[2] = self.target_height
            action = self.move_to_target(hand_position, target_position, gripper_opening)
            if np.linalg.norm(hand_position - target_position) < self.grasp_threshold:
                self.stage = 1
                self.gripper_open = False
        elif self.stage == 1:  # Grasp object 1
            action = np.array([0, 0, 0, -1])  # Close gripper
            if gripper_opening < 0.1:
                self.stage = 2
        elif self.stage == 2:  # Lift object 1
            target_position = object1_position.copy()
            target_position[2] = self.place_height
            action = self.move_to_target(hand_position, target_position, gripper_opening)
            if np.linalg.norm(hand_position - target_position) < self.grasp_threshold:
                self.stage = 3
        elif self.stage == 3:  # Move to goal position
            target_position = self.goal_position.copy()
            target_position[2] = self.place_height
            action = self.move_to_target(hand_position, target_position, gripper_opening)
            if np.linalg.norm(hand_position - target_position) < self.grasp_threshold:
                self.stage = 4
        elif self.stage == 4:  # Place object 1
            action = np.array([0, 0, 0, 1])  # Open gripper
            if gripper_opening > 0.9:
                self.stage = 5
        elif self.stage == 5:  # Move back to initial position
            target_position = np.array([0.005, 0.601, 0.195])
            action = self.move_to_target(hand_position, target_position, gripper_opening)
            if np.linalg.norm(hand_position - target_position) < self.grasp_threshold:
                self.stage = 0
                self.gripper_open = True

        return action

    def move_to_target(self, hand_position, target_position, gripper_opening):
        direction = target_position - hand_position
        distance = np.linalg.norm(direction)
        if distance > 0.05:
            direction /= distance
        action = np.clip(10.0 * direction, -1, 1)
        if self.gripper_open:
            action = np.append(action, 1)  # Open gripper
        else:
            action = np.append(action, -1)  # Close gripper
        return action

def make(task):
    return SawyerController()
