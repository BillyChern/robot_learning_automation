import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.grasp_steps = 15
        self.grasp_count = 0
        self.lift_height = 0.35
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.grasp_steps = 15
        self.grasp_count = 0
        self.lift_height = 0.35
        self.goal_reached = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand = obs[:3]
        object1 = obs[4:7]
        goal = obs[36:39]

        if self.phase == 0:
            # Open gripper
            action = np.array([0.0, 0.0, 0.0, -1.0])
            if obs[3] < 0.5:
                self.phase = 1
        elif self.phase == 1:
            # Move to puck + 0.12 z
            dx = np.clip(10.0 * (object1[0] - hand[0]), -1, 1)
            dy = np.clip(10.0 * (object1[1] - hand[1]), -1, 1)
            dz = np.clip(10.0 * (object1[2] + 0.12 - hand[2]), -1, 1)
            action = np.array([dx, dy, dz, 0.0])
            if np.linalg.norm(hand[:2] - object1[:2]) < 0.05 and hand[2] > object1[2] + 0.12:
                self.phase = 2
        elif self.phase == 2:
            # Descend
            dz = np.clip(10.0 * (0.05 - hand[2]), -1, 1)
            action = np.array([0.0, 0.0, dz, 0.0])
            if hand[2] < 0.05:
                self.phase = 3
        elif self.phase == 3:
            # Close gripper
            action = np.array([0.0, 0.0, 0.0, 1.0])
            self.grasp_count += 1
            if self.grasp_count >= self.grasp_steps:
                self.phase = 4
        elif self.phase == 4:
            # Lift to z 0.35
            dz = np.clip(10.0 * (self.lift_height - hand[2]), -1, 1)
            action = np.array([0.0, 0.0, dz, 0.0])
            if hand[2] > self.lift_height:
                self.phase = 5
        elif self.phase == 5:
            # Move xy to the goal at z 0.35
            dx = np.clip(10.0 * (goal[0] - hand[0]), -1, 1)
            dy = np.clip(10.0 * (goal[1] - hand[1]), -1, 1)
            dz = np.clip(10.0 * (self.lift_height - hand[2]), -1, 1)
            action = np.array([dx, dy, dz, 0.0])
            if np.linalg.norm(hand[:2] - goal[:2]) < 0.05 and hand[2] > self.lift_height:
                self.phase = 6
        elif self.phase == 6:
            # Descend to goal + 0.03 z
            dz = np.clip(10.0 * (goal[2] + 0.03 - hand[2]), -1, 1)
            action = np.array([0.0, 0.0, dz, 0.0])
            if hand[2] > goal[2] + 0.03:
                self.phase = 7
        elif self.phase == 7:
            # Stay closed
            action = np.array([0.0, 0.0, 0.0, 1.0])
            if np.linalg.norm(hand[:3] - goal[:3]) < 0.07:
                self.goal_reached = True

        return action

def make(task):
    return SawyerController()
