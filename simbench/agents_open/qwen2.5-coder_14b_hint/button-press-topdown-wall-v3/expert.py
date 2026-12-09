import numpy as np

class ButtonPressController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.35
        self.goal_z = 0.215
        self.button_z_threshold = 0.024
        self.button_pressed = False

    def reset(self):
        self.phase = 0
        self.button_pressed = False

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        button_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Raise the hand to z = 0.35 at its current xy
            target_xyz = np.array([hand_xyz[0], hand_xyz[1], self.target_z])
            action = self.move_towards(target_xyz, hand_xyz)
            if hand_xyz[2] >= self.target_z - 0.01:
                self.phase = 1
        elif self.phase == 1:
            # Move xy over the button at z = 0.35
            target_xyz = np.array([button_xyz[0], button_xyz[1], self.target_z])
            action = self.move_towards(target_xyz, hand_xyz)
            if np.linalg.norm(hand_xyz[:2] - button_xyz[:2]) < 0.05:
                self.phase = 2
        elif self.phase == 2:
            # Descend toward goal z - 0.08
            target_xyz = np.array([button_xyz[0], button_xyz[1], self.goal_z - 0.08])
            action = self.move_towards(target_xyz, hand_xyz)
            if hand_xyz[2] <= self.goal_z - 0.08 + 0.01:
                self.phase = 3
        elif self.phase == 3:
            # Press the button
            action = np.array([0, 0, -1, 1])
            if np.abs(button_xyz[2] - self.goal_z) < self.button_z_threshold:
                self.button_pressed = True
        else:
            action = np.array([0, 0, 0, 0])

        return action

    def move_towards(self, target_xyz, current_xyz):
        direction = target_xyz - current_xyz
        direction = np.clip(direction * 10.0, -1, 1)
        return np.array([direction[0], direction[1], direction[2], 1])

def make(task):
    return ButtonPressController()
