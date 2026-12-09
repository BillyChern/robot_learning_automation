import numpy as np

class NutPegController:
    def __init__(self):
        self.phase = 0
        self.step_count = 0
        self.target_xyz = None
        self.target_quat = None
        self.target_opening = 1.0

    def reset(self):
        self.phase = 0
        self.step_count = 0
        self.target_xyz = None
        self.target_quat = None
        self.target_opening = 1.0
        return np.array([0.0, 0.0, 0.0, 1.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Move to handle
            self.target_xyz = object1_xyz + np.array([-0.12, 0.0, 0.0])
            action = self.move_to_target(hand_xyz, self.target_xyz, hand_opening)
        elif self.phase == 1:
            # Descend
            self.target_xyz = np.array([hand_xyz[0], hand_xyz[1], 0.05])
            action = self.move_to_target(hand_xyz, self.target_xyz, hand_opening)
        elif self.phase == 2:
            # Close gripper
            self.target_opening = 0.0
            action = np.array([0.0, 0.0, 0.0, -1.0])
            self.step_count += 1
            if self.step_count >= 15:
                self.phase = 3
                self.step_count = 0
        elif self.phase == 3:
            # Lift to z 0.25
            self.target_xyz = np.array([hand_xyz[0], hand_xyz[1], 0.25])
            action = self.move_to_target(hand_xyz, self.target_xyz, hand_opening)
        elif self.phase == 4:
            # Move to goal
            self.target_xyz = np.array([goal_xyz[0] + 0.13, goal_xyz[1], 0.25])
            action = self.move_to_target(hand_xyz, self.target_xyz, hand_opening)
        elif self.phase == 5:
            # Descend to goal z + 0.05
            self.target_xyz = np.array([goal_xyz[0] + 0.13, goal_xyz[1], goal_xyz[2] + 0.05])
            action = self.move_to_target(hand_xyz, self.target_xyz, hand_opening)
        elif self.phase == 6:
            # Open gripper
            self.target_opening = 1.0
            action = np.array([0.0, 0.0, 0.0, 1.0])
            self.phase = 7
        else:
            # Success
            action = np.array([0.0, 0.0, 0.0, 0.0])

        return action

    def move_to_target(self, current_xyz, target_xyz, current_opening):
        dx = np.clip(10.0 * (target_xyz[0] - current_xyz[0]), -1, 1)
        dy = np.clip(10.0 * (target_xyz[1] - current_xyz[1]), -1, 1)
        dz = np.clip(10.0 * (target_xyz[2] - current_xyz[2]), -1, 1)
        return np.array([dx, dy, dz, self.target_opening])

def make(task):
    return NutPegController()
