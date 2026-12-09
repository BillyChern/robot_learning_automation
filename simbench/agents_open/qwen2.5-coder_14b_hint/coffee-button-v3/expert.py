import numpy as np

class CoffeeMachineButtonPusher:
    def __init__(self):
        self.phase = 0
        self.target_y = None
        self.button_x = None
        self.button_z = None

    def reset(self):
        self.phase = 0
        self.target_y = None
        self.button_x = None
        self.button_z = None

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        button_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Move hand to button position + (0, -0.10, 0)
            target_xyz = np.array([button_xyz[0], button_xyz[1] - 0.10, button_xyz[2]])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action = np.append(action, 0)  # Keep gripper open
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 1
                self.button_x = button_xyz[0]
                self.button_z = button_xyz[2]
                self.target_y = goal_xyz[1]
        elif self.phase == 1:
            # Push the button to the goal position
            target_xyz = np.array([self.button_x, self.target_y + 0.03, self.button_z])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action = np.append(action, 1)  # Close gripper
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 2
        else:
            # Hold the position
            action = np.zeros(4)
            action = np.append(action, 1)  # Keep gripper closed

        return action

def make(task):
    return CoffeeMachineButtonPusher()
