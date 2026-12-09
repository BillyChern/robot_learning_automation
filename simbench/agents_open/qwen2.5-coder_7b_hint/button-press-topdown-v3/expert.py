import numpy as np

class ButtonPressController:
    def __init__(self):
        self.phase = 0
        self.target_z = None
        self.button_z = None

    def reset(self):
        self.phase = 0
        self.target_z = None
        self.button_z = None

    def act(self, obs):
        hand_xyz = obs[:3]
        button_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Phase 0: Raise the hand to z = 0.35
            target_z = 0.35
            if hand_xyz[2] < target_z:
                return np.array([0, 0, 1, 1])  # Move up and close gripper
            else:
                self.phase = 1
                self.target_z = target_z
                self.button_z = button_xyz[2]

        elif self.phase == 1:
            # Phase 1: Move over the button (keep z = 0.35)
            if abs(hand_xyz[0] - button_xyz[0]) > 0.01:
                return np.array([1 if hand_xyz[0] < button_xyz[0] else -1, 0, 0, 1])  # Move horizontally and close gripper
            elif abs(hand_xyz[1] - button_xyz[1]) > 0.01:
                return np.array([0, 1 if hand_xyz[1] < button_xyz[1] else -1, 0, 1])  # Move horizontally and close gripper
            else:
                self.phase = 2
                self.target_z = self.button_z - 0.08

        elif self.phase == 2:
            # Phase 2: Descend toward z = goal z - 0.08
            if hand_xyz[2] > self.target_z:
                return np.array([0, 0, -1, 1])  # Move down and close gripper
            else:
                # Check if button is pressed
                if abs(button_xyz[2] - goal_xyz[2]) < 0.024:
                    return np.array([0, 0, 0, 0])  # Stop
                else:
                    return np.array([0, 0, -1, 1])  # Move down and close gripper

        return np.array([0, 0, 0, 1])  # Default action (close gripper)

def make(task):
    return ButtonPressController()
