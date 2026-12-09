import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.steps = 0
        self.target_height = 0.05
        self.lift_height = 0.35
        self.goal_height = 0.3
        self.close_steps = 15
        self.close_count = 0
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.steps = 0
        self.close_count = 0
        self.goal_reached = False

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        puck_pos = obs[4:7]
        goal_pos = obs[36:39]

        if self.phase == 0:  # Open gripper
            if hand_opening < 0.99:
                return np.array([0, 0, 0, 1])
            else:
                self.phase = 1
                self.steps = 0

        if self.phase == 1:  # Move hand to puck + 0.12 z
            target_pos = np.array([puck_pos[0], puck_pos[1], puck_pos[2] + 0.12])
            action = 10.0 * (target_pos - hand_pos)
            action = np.clip(action, -1, 1)
            if np.linalg.norm(target_pos - hand_pos) < 0.01:
                self.phase = 2
                self.steps = 0
            return action

        if self.phase == 2:  # Descend to target_height
            target_pos = np.array([puck_pos[0], puck_pos[1], self.target_height])
            action = 10.0 * (target_pos - hand_pos)
            action = np.clip(action, -1, 1)
            if hand_pos[2] < self.target_height + 0.01:
                self.phase = 3
                self.steps = 0
            return action

        if self.phase == 3:  # Close gripper
            if self.close_count < self.close_steps:
                self.close_count += 1
                return np.array([0, 0, 0, -1])
            else:
                self.phase = 4
                self.steps = 0

        if self.phase == 4:  # Lift to lift_height
            target_pos = np.array([puck_pos[0], puck_pos[1], self.lift_height])
            action = 10.0 * (target_pos - hand_pos)
            action = np.clip(action, -1, 1)
            if hand_pos[2] > self.lift_height - 0.01:
                self.phase = 5
                self.steps = 0
            return action

        if self.phase == 5:  # Move xy to goal at lift_height
            target_pos = np.array([goal_pos[0], goal_pos[1], self.lift_height])
            action = 10.0 * (target_pos - hand_pos)
            action = np.clip(action, -1, 1)
            if np.linalg.norm(target_pos[:2] - hand_pos[:2]) < 0.01:
                self.phase = 6
                self.steps = 0
            return action

        if self.phase == 6:  # Descend to goal_height + 0.03 z
            target_pos = np.array([goal_pos[0], goal_pos[1], self.goal_height + 0.03])
            action = 10.0 * (target_pos - hand_pos)
            action = np.clip(action, -1, 1)
            if hand_pos[2] < self.goal_height + 0.01:
                self.phase = 7
                self.steps = 0
            return action

        if self.phase == 7:  # Stay closed and check success
            if np.linalg.norm(hand_pos[:2] - goal_pos[:2]) < 0.07:
                self.goal_reached = True
            return np.array([0, 0, 0, 0])

def make(task):
    return SawyerController()
