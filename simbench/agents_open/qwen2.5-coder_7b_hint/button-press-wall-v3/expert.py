import numpy as np

class ButtonPusher:
    def __init__(self):
        self.phase = 0
        self.button_x = None
        self.button_y = None
        self.button_z = None
        self.goal_y = None

    def reset(self, obs):
        self.phase = 0
        self.button_x = obs[4]
        self.button_y = obs[5]
        self.button_z = obs[6]
        self.goal_y = obs[36] + 0.03
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_x, hand_y, hand_z, hand_open = obs[0], obs[1], obs[2], obs[3]
        button_x, button_y, button_z = self.button_x, self.button_y, self.button_z
        goal_y = self.goal_y

        if self.phase == 0:
            # Move to (button x, 0.45, 0.30)
            dx = np.clip(10.0 * (button_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (0.45 - hand_y), -1, 1)
            dz = np.clip(10.0 * (0.30 - hand_z), -1, 1)
            effort = 1.0
            if abs(dx) < 0.01 and abs(dy) < 0.01 and abs(dz) < 0.01:
                self.phase = 1
            return np.array([dx, dy, dz, effort])

        elif self.phase == 1:
            # Move to (button x, button y - 0.04, 0.30)
            dx = np.clip(10.0 * (button_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (button_y - 0.04 - hand_y), -1, 1)
            dz = np.clip(10.0 * (0.30 - hand_z), -1, 1)
            effort = 1.0
            if abs(dx) < 0.01 and abs(dy) < 0.01 and abs(dz) < 0.01:
                self.phase = 2
            return np.array([dx, dy, dz, effort])

        elif self.phase == 2:
            # Descend to button + (0, -0.04, 0)
            dx = np.clip(10.0 * (button_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (button_y - 0.04 - hand_y), -1, 1)
            dz = np.clip(10.0 * (button_z - hand_z), -1, 1)
            effort = 1.0
            if abs(dx) < 0.01 and abs(dy) < 0.01 and abs(dz) < 0.01:
                self.phase = 3
            return np.array([dx, dy, dz, effort])

        elif self.phase == 3:
            # Push to (button x, goal y + 0.03, button z)
            dx = np.clip(10.0 * (button_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (goal_y - hand_y), -1, 1)
            dz = np.clip(10.0 * (button_z - hand_z), -1, 1)
            effort = -1.0
            if abs(dx) < 0.01 and abs(dy) < 0.01 and abs(dz) < 0.01:
                self.phase = 4
            return np.array([dx, dy, dz, effort])

        elif self.phase == 4:
            # Final position
            return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return ButtonPusher()
