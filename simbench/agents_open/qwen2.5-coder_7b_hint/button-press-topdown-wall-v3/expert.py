import numpy as np

class ButtonPressController:
    def __init__(self):
        self.phase = 0
        self.button_z_target = 0.215
        self.button_z_tolerance = 0.024
        self.raise_height = 0.35
        self.move_speed = 0.1

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        button_xyz = obs[4:7]
        button_z = button_xyz[2]

        if self.phase == 0:
            # Raise the hand to z 0.35 at its current xy
            if hand_xyz[2] < self.raise_height:
                action = np.array([0, 0, self.move_speed, 1])
            else:
                self.phase = 1
                action = np.array([0, 0, 0, 1])  # Hold position
        elif self.phase == 1:
            # Move xy over the button at z 0.35
            if np.linalg.norm(hand_xyz[:2] - button_xyz[:2]) > 0.05:
                action = np.array([np.clip((button_xyz[0] - hand_xyz[0]) * 10, -1, 1),
                                   np.clip((button_xyz[1] - hand_xyz[1]) * 10, -1, 1),
                                   0, 1])
            else:
                self.phase = 2
                action = np.array([0, 0, 0, 1])  # Hold position
        elif self.phase == 2:
            # Descend toward goal z - 0.08
            if hand_xyz[2] > self.button_z_target + self.button_z_tolerance:
                action = np.array([0, 0, -self.move_speed, 1])
            else:
                self.phase = 3
                action = np.array([0, 0, 0, 1])  # Hold position
        elif self.phase == 3:
            # Check if button is pressed
            if abs(button_z - self.button_z_target) < self.button_z_tolerance:
                action = np.array([0, 0, 0, 1])  # Hold position
            else:
                action = np.array([0, 0, -self.move_speed, 1])  # Continue descending

        return action

def make(task):
    return ButtonPressController()
