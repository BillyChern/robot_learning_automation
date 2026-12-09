import numpy as np

class ButtonPressController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.35
        self.goal_z = 0.215
        self.button_z = 0.31
        self.button_radius = 0.05
        self.finger_effort = 1.0

    def reset(self):
        self.phase = 0
        self.target_z = 0.35
        self.finger_effort = 1.0

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        button_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if hand_opening > 0.5:
            self.finger_effort = 1.0

        if self.phase == 0:
            # Raise the hand to z = 0.35 at its current xy
            dx = 0.0
            dy = 0.0
            dz = np.clip((self.target_z - hand_xyz[2]) * 10.0, -1.0, 1.0)
            if abs(dz) < 0.01:
                self.phase = 1
        elif self.phase == 1:
            # Move xy over the button while keeping z = 0.35
            dx = np.clip((button_xyz[0] - hand_xyz[0]) * 10.0, -1.0, 1.0)
            dy = np.clip((button_xyz[1] - hand_xyz[1]) * 10.0, -1.0, 1.0)
            dz = 0.0
            if np.linalg.norm(button_xyz[:2] - hand_xyz[:2]) < self.button_radius:
                self.phase = 2
        elif self.phase == 2:
            # Descend toward z = goal_z - 0.08
            dx = 0.0
            dy = 0.0
            dz = np.clip((self.goal_z - 0.08 - hand_xyz[2]) * 10.0, -1.0, 1.0)
            if abs(dz) < 0.01:
                self.phase = 3

        return np.array([dx, dy, dz, self.finger_effort])

def make(task):
    return ButtonPressController()
