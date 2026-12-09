import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.steps_in_phase = 0
        self.target_z = 0.25
        self.target_xy = None
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.steps_in_phase = 0
        self.target_z = 0.25
        self.target_xy = None
        self.goal_reached = False

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        puck_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:  # Open gripper
            if hand_opening < 0.99:
                return np.array([0, 0, 0, 1])
            else:
                self.phase += 1
                self.steps_in_phase = 0
                self.target_xy = puck_xyz[:2] + np.array([0, 0.12])

        elif self.phase == 1:  # Move hand to puck + 0.12 z
            action = np.clip(10.0 * (self.target_xy - hand_xyz[:2]), -1, 1)
            action = np.append(action, np.clip(10.0 * (self.target_z - hand_xyz[2]), -1, 1))
            action = np.append(action, 0)
            if np.linalg.norm(hand_xyz[:2] - self.target_xy) < 0.01 and np.abs(hand_xyz[2] - self.target_z) < 0.01:
                self.phase += 1
                self.steps_in_phase = 0
                self.target_z = 0.05

        elif self.phase == 2:  # Descend to near 0.05 z
            action = np.array([0, 0, -1, 0])
            if hand_xyz[2] < self.target_z + 0.01:
                self.phase += 1
                self.steps_in_phase = 0

        elif self.phase == 3:  # Close gripper
            if self.steps_in_phase < 15:
                action = np.array([0, 0, 0, -1])
                self.steps_in_phase += 1
            else:
                self.phase += 1
                self.steps_in_phase = 0
                self.target_z = 0.25

        elif self.phase == 4:  # Lift to z 0.25
            action = np.array([0, 0, 1, 0])
            if hand_xyz[2] > self.target_z - 0.01:
                self.phase += 1
                self.steps_in_phase = 0
                self.target_xy = goal_xyz[:2]

        elif self.phase == 5:  # Move xy to goal at z 0.25
            action = np.clip(10.0 * (self.target_xy - hand_xyz[:2]), -1, 1)
            action = np.append(action, 0)
            action = np.append(action, 0)
            if np.linalg.norm(hand_xyz[:2] - self.target_xy) < 0.01:
                self.phase += 1
                self.steps_in_phase = 0
                self.target_z = goal_xyz[2] + 0.01

        elif self.phase == 6:  # Descend to goal + 0.01 z
            action = np.array([0, 0, -1, 0])
            if hand_xyz[2] < self.target_z + 0.01:
                self.phase += 1
                self.steps_in_phase = 0

        elif self.phase == 7:  # Stay closed and check for success
            action = np.array([0, 0, 0, 0])
            if np.linalg.norm(puck_xyz - goal_xyz) < 0.07:
                self.goal_reached = True

        if self.goal_reached:
            return np.array([0, 0, 0, 0])

        return action

def make(task):
    return SawyerController()
