import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.25
        self.approach_distance = 0.1
        self.finger_effort = 0.0

    def reset(self):
        self.phase = 0
        self.finger_effort = 0.0

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        handle_pos = obs[4:7]
        goal_pos = obs[36:39]

        if self.phase == 0:  # Approach the handle from the side
            target_pos = np.array([handle_pos[0] + self.approach_distance, handle_pos[1], handle_pos[2]])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action[3] = 0.0  # Keep the fingers open

            if np.linalg.norm(target_pos[:2] - hand_pos[:2]) < 0.02:
                self.phase = 1

        elif self.phase == 1:  # Get the fingertips under the bar
            target_pos = np.array([handle_pos[0], handle_pos[1], handle_pos[2]])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action[3] = 0.0  # Keep the fingers open

            if np.linalg.norm(target_pos[:2] - hand_pos[:2]) < 0.01:
                self.phase = 2

        elif self.phase == 2:  # Close the fingers
            target_pos = np.array([handle_pos[0], handle_pos[1], handle_pos[2]])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action[3] = 1.0  # Close the fingers

            if hand_opening < 0.5:
                self.phase = 3

        elif self.phase == 3:  # Lift the handle slowly
            target_pos = np.array([handle_pos[0], handle_pos[1], self.target_z])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action[3] = 0.0  # Keep the fingers closed

            if hand_pos[2] >= self.target_z - 0.01:
                self.phase = 4

        elif self.phase == 4:  # Hold the handle at the target height
            target_pos = np.array([handle_pos[0], handle_pos[1], self.target_z])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action[3] = 0.0  # Keep the fingers closed

        return action

def make(task):
    return SawyerController()
