import numpy as np

class LidPlacer:
    def __init__(self):
        self.phase = 0
        self.steps = 0
        self.target_z = 0.0
        self.target_xy = np.array([0.0, 0.0])
        self.gripper_open = True

    def reset(self):
        self.phase = 0
        self.steps = 0
        self.target_z = 0.0
        self.target_xy = np.array([0.0, 0.0])
        self.gripper_open = True
        return np.array([0.0, 0.0, 0.0, 1.0])

    def act(self, obs):
        hand = obs[:3]
        opening = obs[3]
        lid = obs[4:7]
        goal = obs[36:39]

        if self.phase == 0:  # Open gripper
            if opening < 0.99:
                self.gripper_open = True
                return np.array([0.0, 0.0, 0.0, 1.0])
            else:
                self.phase = 1
                self.steps = 0
                self.target_z = lid[2] + 0.12
                self.target_xy = lid[:2]

        if self.phase == 1:  # Move hand to lid + 0.12 z
            if self.steps < 5:
                self.target_z = lid[2] + 0.12
                self.target_xy = lid[:2]
            if np.linalg.norm(hand[:2] - self.target_xy) > 0.01 or abs(hand[2] - self.target_z) > 0.01:
                action = np.clip(10.0 * (np.array([self.target_xy[0], self.target_xy[1], self.target_z]) - hand), -1, 1)
                action[3] = 0.0 if self.gripper_open else -1.0
                return action
            else:
                self.phase = 2
                self.steps = 0
                self.target_z = 0.05

        if self.phase == 2:  # Descend to z 0.05
            if hand[2] > self.target_z:
                action = np.clip(10.0 * (np.array([hand[0], hand[1], self.target_z]) - hand), -1, 1)
                action[3] = 0.0 if self.gripper_open else -1.0
                return action
            else:
                self.phase = 3
                self.steps = 0

        if self.phase == 3:  # Close gripper
            if self.steps < 15:
                self.gripper_open = False
                return np.array([0.0, 0.0, 0.0, -1.0])
            else:
                self.phase = 4
                self.steps = 0
                self.target_z = 0.25

        if self.phase == 4:  # Lift to z 0.25
            if hand[2] < self.target_z:
                action = np.clip(10.0 * (np.array([hand[0], hand[1], self.target_z]) - hand), -1, 1)
                action[3] = 0.0 if self.gripper_open else -1.0
                return action
            else:
                self.phase = 5
                self.steps = 0
                self.target_xy = goal[:2]

        if self.phase == 5:  # Move xy over the goal at z 0.25
            if np.linalg.norm(hand[:2] - self.target_xy) > 0.01:
                action = np.clip(10.0 * (np.array([self.target_xy[0], self.target_xy[1], self.target_z]) - hand), -1, 1)
                action[3] = 0.0 if self.gripper_open else -1.0
                return action
            else:
                self.phase = 6
                self.steps = 0
                self.target_z = goal[2] + 0.05

        if self.phase == 6:  # Lower the hand to goal z + 0.05
            if hand[2] > self.target_z:
                action = np.clip(10.0 * (np.array([hand[0], hand[1], self.target_z]) - hand), -1, 1)
                action[3] = 0.0 if self.gripper_open else -1.0
                return action
            else:
                self.phase = 7
                self.steps = 0

        if self.phase == 7:  # Open gripper
            if self.steps < 15:
                self.gripper_open = True
                return np.array([0.0, 0.0, 0.0, 1.0])
            else:
                self.phase = 8

        if self.phase == 8:  # Move away from the goal
            if np.linalg.norm(hand[:2] - goal[:2]) < 0.1:
                action = np.clip(10.0 * (np.array([goal[0] + 0.1, goal[1] + 0.1, hand[2]]) - hand), -1, 1)
                action[3] = 0.0 if self.gripper_open else -1.0
                return action
            else:
                return np.array([0.0, 0.0, 0.0, 0.0])

        self.steps += 1
        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return LidPlacer()
