import numpy as np

class ButtonPressController:
    def __init__(self):
        self.phase = 0
        self.button_x = 0.009
        self.button_y = 0.678
        self.button_z = 0.115
        self.goal_y = 0.771
        self.goal_y_offset = 0.09
        self.goal_y_threshold = 0.02
        self.close_threshold = 0.01

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        button_x, button_y, button_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if self.phase == 0:
            # Move to the button
            dx = np.clip(10.0 * (self.button_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (self.button_y - hand_y), -1, 1)
            dz = np.clip(10.0 * (self.button_z - hand_z), -1, 1)
            if abs(dy) < self.close_threshold:
                self.phase = 1
            return np.array([dx, dy, dz, 1.0])

        elif self.phase == 1:
            # Push the button
            dx = np.clip(10.0 * (self.button_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (self.goal_y + self.goal_y_offset - hand_y), -1, 1)
            dz = np.clip(10.0 * (self.button_z - hand_z), -1, 1)
            if abs(dy) < self.close_threshold:
                return np.array([dx, dy, dz, -1.0])
            else:
                return np.array([dx, dy, dz, -1.0])

        else:
            return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return ButtonPressController()
