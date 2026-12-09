import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.30
        self.finger_effort = 0.0

    def reset(self):
        self.phase = 0
        self.target_z = 0.30
        self.finger_effort = 0.0

    def act(self, obs):
        hand_pos = obs[:3]
        goal_pos = obs[36:39]

        if self.phase == 0:
            # Raise the hand to z = 0.30 at the current xy
            target_pos = np.array([hand_pos[0], hand_pos[1], self.target_z])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action = np.append(action, self.finger_effort)

            if np.isclose(hand_pos[2], self.target_z, atol=0.01):
                self.phase = 1

        elif self.phase == 1:
            # Move xy to the goal at z = 0.30
            target_pos = np.array([goal_pos[0], goal_pos[1], self.target_z])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action = np.append(action, self.finger_effort)

            if np.linalg.norm(hand_pos[:2] - goal_pos[:2]) < 0.05:
                self.phase = 2

        elif self.phase == 2:
            # Move straight to the goal
            target_pos = goal_pos
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action = np.append(action, self.finger_effort)

            # Check if the fingertips are within 0.05 of the goal
            fingertips_pos = hand_pos + np.array([0, 0, -0.045])
            if np.linalg.norm(fingertips_pos - goal_pos) < 0.05:
                self.phase = 3

        else:
            # Hold the position
            action = np.zeros(4)
            action = np.append(action, self.finger_effort)

        return action

def make(task):
    return SawyerController()
