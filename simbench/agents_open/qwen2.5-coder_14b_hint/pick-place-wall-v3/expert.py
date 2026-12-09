import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.step_count = 0
        self.puck_grasped = False
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.step_count = 0
        self.puck_grasped = False
        self.goal_reached = False

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        puck_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        action = np.zeros(4)

        if self.phase == 0:  # Open gripper
            if hand_opening < 0.99:
                action[3] = 1.0
            else:
                self.phase = 1
                self.step_count = 0

        elif self.phase == 1:  # Move hand to puck + 0.12 z
            target_xyz = np.array([puck_xyz[0], puck_xyz[1], puck_xyz[2] + 0.12])
            action[:3] = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 2
                self.step_count = 0

        elif self.phase == 2:  # Descend to puck
            target_xyz = np.array([puck_xyz[0], puck_xyz[1], 0.05])
            action[:3] = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if hand_xyz[2] < 0.06:
                self.phase = 3
                self.step_count = 0

        elif self.phase == 3:  # Close gripper
            if hand_opening > 0.01:
                action[3] = -1.0
            else:
                self.puck_grasped = True
                self.phase = 4
                self.step_count = 0

        elif self.phase == 4:  # Lift straight up to z 0.30
            target_xyz = np.array([puck_xyz[0], puck_xyz[1], 0.30])
            action[:3] = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if hand_xyz[2] > 0.29:
                self.phase = 5
                self.step_count = 0

        elif self.phase == 5:  # Move xy to goal at z 0.30
            target_xyz = np.array([goal_xyz[0], goal_xyz[1], 0.30])
            action[:3] = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz[:2] - hand_xyz[:2]) < 0.01:
                self.phase = 6
                self.step_count = 0

        elif self.phase == 6:  # Descend to goal + 0.02 z
            target_xyz = np.array([goal_xyz[0], goal_xyz[1], goal_xyz[2] + 0.02])
            action[:3] = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if hand_xyz[2] < goal_xyz[2] + 0.03:
                self.phase = 7
                self.step_count = 0

        elif self.phase == 7:  # Stay closed
            if self.step_count > 50:
                self.goal_reached = True
            self.step_count += 1

        return action

def make(task):
    return SawyerController()
