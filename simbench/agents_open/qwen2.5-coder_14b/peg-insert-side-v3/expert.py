import numpy as np

class SawyerController:
    def __init__(self):
        self.stage = 0
        self.target_height = 0.13
        self.target_x = -0.27
        self.target_y = 0.55
        self.target_z = 0.13
        self.gripper_open = 1.0
        self.gripper_close = 0.0
        self.gripper_threshold = 0.05
        self.move_speed = 0.02
        self.insert_speed = 0.01
        self.insert_distance = 0.05

    def reset(self):
        self.stage = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        object1_quat = obs[7:11]
        goal_xyz = obs[36:39]

        if self.stage == 0:
            # Move to above the peg
            target_xyz = np.array([object1_xyz[0], object1_xyz[1], self.target_height])
            action = self.move_to_target(hand_xyz, target_xyz)
            if np.linalg.norm(hand_xyz - target_xyz) < self.move_speed:
                self.stage = 1
        elif self.stage == 1:
            # Close the gripper
            if hand_opening > self.gripper_threshold:
                action = [0, 0, 0, -1]
            else:
                self.stage = 2
                action = [0, 0, 0, 0]
        elif self.stage == 2:
            # Move to above the hole
            target_xyz = np.array([self.target_x, self.target_y, self.target_height])
            action = self.move_to_target(hand_xyz, target_xyz)
            if np.linalg.norm(hand_xyz - target_xyz) < self.move_speed:
                self.stage = 3
        elif self.stage == 3:
            # Insert the peg into the hole
            target_xyz = np.array([self.target_x, self.target_y, self.target_z])
            action = self.move_to_target(hand_xyz, target_xyz)
            if np.linalg.norm(hand_xyz - target_xyz) < self.insert_speed:
                self.stage = 4
        elif self.stage == 4:
            # Hold the peg in the hole
            action = [0, 0, 0, 0]
        else:
            action = [0, 0, 0, 0]

        return np.array(action)

    def move_to_target(self, current_xyz, target_xyz):
        direction = target_xyz - current_xyz
        distance = np.linalg.norm(direction)
        if distance < self.move_speed:
            return direction / distance * distance
        else:
            return direction / distance * self.move_speed

def make(task):
    return SawyerController()
