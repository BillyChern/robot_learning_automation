import numpy as np

class BasketballDunkController:
    def __init__(self):
        self.phase = 0
        self.target_xyz = None
        self.target_quat = None
        self.close_steps = 15
        self.close_count = 0

    def reset(self):
        self.phase = 0
        self.close_steps = 15
        self.close_count = 0
        return np.zeros(4)

    def act(self, obs):
        hand_xyz = obs[:3]
        ball_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Move to ball + 0.12 z
            self.target_xyz = ball_xyz + np.array([0, 0, 0.12])
            self.phase = 1
        elif self.phase == 1:
            # Descend to z 0.05
            if hand_xyz[2] < 0.05:
                self.target_xyz = np.array([hand_xyz[0], hand_xyz[1], 0.05])
                self.phase = 2
            else:
                self.target_xyz = hand_xyz + np.array([0, 0, -0.01])
        elif self.phase == 2:
            # Close gripper
            if self.close_count < self.close_steps:
                return np.array([0, 0, 0, -1])
            else:
                self.close_count = 0
                self.phase = 3
        elif self.phase == 3:
            # Lift straight up to z 0.35
            if hand_xyz[2] < 0.35:
                self.target_xyz = np.array([hand_xyz[0], hand_xyz[1], 0.35])
                self.phase = 4
            else:
                self.target_xyz = hand_xyz + np.array([0, 0, 0.01])
        elif self.phase == 4:
            # Move xy over the hoop at z 0.35
            hoop_x = goal_xyz[0]
            hoop_y = goal_xyz[1]
            self.target_xyz = np.array([hoop_x, hoop_y, 0.35])
            self.phase = 5
        elif self.phase == 5:
            # Move to (hoop x, hoop y, 0.33) and stay closed
            if hand_xyz[2] < 0.33:
                self.target_xyz = np.array([hand_xyz[0], hand_xyz[1], 0.33])
                self.phase = 6
            else:
                self.target_xyz = hand_xyz + np.array([0, 0, 0.01])
        elif self.phase == 6:
            # Stay closed
            return np.array([0, 0, 0, -1])

        dx = self.target_xyz[0] - hand_xyz[0]
        dy = self.target_xyz[1] - hand_xyz[1]
        dz = self.target_xyz[2] - hand_xyz[2]
        effort = 0 if self.phase < 3 else -1

        return np.array([dx, dy, dz, effort])

def make(task):
    return BasketballDunkController()
