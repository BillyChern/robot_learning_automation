import numpy as np

class BasketballDunkController:
    def __init__(self):
        self.phase = 0
        self.steps_in_phase = 0
        self.target_z = 0.12
        self.target_opening = 1.0
        self.target_xyz = np.array([0, 0, 0])
        self.hoop_xyz = np.array([0, 0, 0])

    def reset(self):
        self.phase = 0
        self.steps_in_phase = 0
        self.target_z = 0.12
        self.target_opening = 1.0
        self.target_xyz = np.array([0, 0, 0])
        self.hoop_xyz = np.array([0, 0, 0])

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        ball_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:  # Open gripper
            if hand_opening > 0.9:
                self.phase += 1
                self.steps_in_phase = 0
                self.target_xyz = ball_xyz + np.array([0, 0, 0.12])
            return np.array([0, 0, 0, 1])

        elif self.phase == 1:  # Move hand to ball + 0.12 z
            if np.linalg.norm(hand_xyz - self.target_xyz) < 0.02:
                self.phase += 1
                self.steps_in_phase = 0
                self.target_z = 0.05
            else:
                action = 10.0 * (self.target_xyz - hand_xyz)
                return np.clip(action, -1, 1)

        elif self.phase == 2:  # Descend (hand stops near z 0.05)
            if hand_xyz[2] < self.target_z + 0.01:
                self.phase += 1
                self.steps_in_phase = 0
                self.target_opening = 0.0
            else:
                action = 10.0 * (np.array([hand_xyz[0], hand_xyz[1], self.target_z]) - hand_xyz)
                return np.clip(action, -1, 1)

        elif self.phase == 3:  # Close gripper
            if self.steps_in_phase >= 15:
                self.phase += 1
                self.steps_in_phase = 0
                self.target_xyz = np.array([hand_xyz[0], hand_xyz[1], 0.35])
            else:
                self.steps_in_phase += 1
                return np.array([0, 0, 0, -1])

        elif self.phase == 4:  # Lift straight up to z 0.35
            if hand_xyz[2] > self.target_z - 0.01:
                self.phase += 1
                self.steps_in_phase = 0
                self.hoop_xyz = goal_xyz
                self.target_xyz = np.array([self.hoop_xyz[0], self.hoop_xyz[1], 0.35])
            else:
                action = 10.0 * (np.array([hand_xyz[0], hand_xyz[1], self.target_z]) - hand_xyz)
                return np.clip(action, -1, 1)

        elif self.phase == 5:  # Move xy over the hoop at z 0.35
            if np.linalg.norm(hand_xyz[:2] - self.hoop_xyz[:2]) < 0.02:
                self.phase += 1
                self.steps_in_phase = 0
                self.target_xyz = np.array([self.hoop_xyz[0], self.hoop_xyz[1], 0.33])
            else:
                action = 10.0 * (np.array([self.hoop_xyz[0], self.hoop_xyz[1], hand_xyz[2]]) - hand_xyz)
                return np.clip(action, -1, 1)

        elif self.phase == 6:  # Go to (hoop x, hoop y, 0.33) and stay closed
            if np.linalg.norm(hand_xyz - self.target_xyz) < 0.02:
                return np.array([0, 0, 0, 0])
            else:
                action = 10.0 * (self.target_xyz - hand_xyz)
                return np.clip(action, -1, 1)

def make(task):
    return BasketballDunkController()
