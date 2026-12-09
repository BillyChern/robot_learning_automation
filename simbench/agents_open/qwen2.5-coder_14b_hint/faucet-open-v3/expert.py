import numpy as np

class FaucetController:
    def __init__(self):
        self.phase = 0
        self.steps = 0

    def reset(self):
        self.phase = 0
        self.steps = 0

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        handle_pos = obs[4:7]
        goal_pos = obs[36:39]

        if self.phase == 0:
            # Move hand to handle position
            target_pos = np.array([-0.05, 0, 0.12])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action[3] = 1.0  # Keep gripper open
            if np.linalg.norm(target_pos - hand_pos) < 0.01:
                self.phase = 1
        elif self.phase == 1:
            # Descend to handle position
            target_pos = np.array([-0.05, 0, 0])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action[3] = 1.0  # Keep gripper open
            if np.linalg.norm(target_pos - hand_pos) < 0.01:
                self.phase = 2
        elif self.phase == 2:
            # Drive hand to goal position
            target_pos = np.array([0, 0, -0.01]) + goal_pos
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action[3] = -1.0  # Close gripper
            self.steps += 1
            if self.steps >= 100:
                self.phase = 3
        else:
            # Hold position
            action = np.zeros(4)
            action[3] = -1.0  # Keep gripper closed

        return action

def make(task):
    return FaucetController()
