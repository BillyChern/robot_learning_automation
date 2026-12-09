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

        # Phase 0: Move hand to handle position
        if self.phase == 0:
            target_pos = handle_pos + np.array([0.05, 0, 0.12])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action = np.append(action, 0)  # Keep gripper open
            if np.linalg.norm(hand_pos - target_pos) < 0.01:
                self.phase = 1
                self.steps = 0
            return action

        # Phase 1: Descend to handle position
        if self.phase == 1:
            target_pos = handle_pos + np.array([0.05, 0, 0])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action = np.append(action, 0)  # Keep gripper open
            if np.linalg.norm(hand_pos - target_pos) < 0.01:
                self.phase = 2
                self.steps = 0
            return action

        # Phase 2: Drive hand to goal position
        if self.phase == 2:
            target_pos = goal_pos + np.array([0, 0, -0.01])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action = np.append(action, 1)  # Close gripper
            self.steps += 1
            if self.steps > 100:
                self.phase = 3
            return action

        # Phase 3: Hold the position
        if self.phase == 3:
            target_pos = goal_pos + np.array([0, 0, -0.01])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action = np.append(action, 1)  # Keep gripper closed
            return action

def make(task):
    return FaucetController()
