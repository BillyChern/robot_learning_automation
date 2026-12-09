import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.hammer_head_pos = np.array([0.009, 0.442, 0.0]) + np.array([0.16, 0, 0])
        self.nail_pos = np.array([0.24, 0.64, 0.11])
        self.goal_pos = np.array([0.24, 0.74, 0.11])
        self.close_steps = 15
        self.push_steps = 100
        self.push_count = 0

    def reset(self):
        self.phase = 0
        self.close_steps = 15
        self.push_steps = 100
        self.push_count = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        nail_pos = obs[11:14]
        goal_pos = obs[36:39]

        if self.phase == 0:
            # Move to hammer
            action = np.clip(10.0 * (self.hammer_head_pos - hand_pos), -1, 1)
            if np.linalg.norm(action) < 0.1:
                self.phase = 1
                action = np.array([0.0, 0.0, 0.12, 0.0])  # Descend
        elif self.phase == 1:
            # Descend
            action = np.clip(10.0 * (self.hammer_head_pos - hand_pos), -1, 1)
            if hand_pos[2] < 0.05:
                self.phase = 2
                action = np.array([0.0, 0.0, 0.0, -1.0])  # Close
        elif self.phase == 2:
            # Close
            action = np.array([0.0, 0.0, 0.0, -1.0])
            self.close_steps -= 1
            if self.close_steps <= 0:
                self.phase = 3
                action = np.array([0.0, 0.0, 0.12, 0.0])  # Lift to z 0.12
        elif self.phase == 3:
            # Move to nail
            action = np.clip(10.0 * (self.nail_pos - hand_pos), -1, 1)
            if np.linalg.norm(action) < 0.1:
                self.phase = 4
                action = np.array([0.0, 0.0, 0.12, 0.0])  # Descend
        elif self.phase == 4:
            # Descend
            action = np.clip(10.0 * (self.nail_pos - hand_pos), -1, 1)
            if hand_pos[2] < 0.05:
                self.phase = 5
                action = np.array([0.0, 0.0, 0.0, -1.0])  # Close
        elif self.phase == 5:
            # Close
            action = np.array([0.0, 0.0, 0.0, -1.0])
            self.close_steps -= 1
            if self.close_steps <= 0:
                self.phase = 6
                action = np.array([0.0, 0.0, 0.12, 0.0])  # Lift to z 0.12
        elif self.phase == 6:
            # Move to push position
            push_pos = self.nail_pos - np.array([0.16, 0.15, 0.0])
            action = np.clip(10.0 * (push_pos - hand_pos), -1, 1)
            if np.linalg.norm(action) < 0.1:
                self.phase = 7
                action = np.array([0.0, 0.0, 0.12, 0.0])  # Descend
        elif self.phase == 7:
            # Descend
            action = np.clip(10.0 * (push_pos - hand_pos), -1, 1)
            if hand_pos[2] < 0.05:
                self.phase = 8
                action = np.array([0.0, 0.0, 0.0, -1.0])  # Close
        elif self.phase == 8:
            # Close
            action = np.array([0.0, 0.0, 0.0, -1.0])
            self.close_steps -= 1
            if self.close_steps <= 0:
                self.phase = 9
                action = np.array([0.0, 0.0, 0.12, 0.0])  # Lift to z 0.12
        elif self.phase == 9:
            # Push
            push_pos = self.nail_pos - np.array([0.16, 0.12, 0.0])
            action = np.clip(10.0 * (push_pos - hand_pos), -1, 1)
            self.push_count += 1
            if self.push_count >= self.push_steps:
                self.phase = 10
                action = np.array([0.0, 0.0, 0.0, 0.0])  # Stop

        return action

def make(task):
    return SawyerController()
