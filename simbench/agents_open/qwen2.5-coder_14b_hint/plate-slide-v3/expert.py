import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.target_pos = None
        self.start_pos = None
        self.goal_pos = None

    def reset(self):
        self.phase = 0
        self.target_pos = None
        self.start_pos = None
        self.goal_pos = None

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        object1_pos = obs[4:7]
        goal_pos = obs[36:39]

        if self.phase == 0:
            # Move hand to above the plate
            self.target_pos = np.array([object1_pos[0], object1_pos[1] + 0.06, 0.10])
            self.start_pos = hand_pos
            self.phase = 1

        if self.phase == 1:
            # Move hand to behind the plate
            if np.linalg.norm(hand_pos - self.target_pos) < 0.01:
                self.target_pos = np.array([object1_pos[0], object1_pos[1] - 0.06, 0.05])
                self.phase = 2

        if self.phase == 2:
            # Move hand to goal position
            if np.linalg.norm(hand_pos - self.target_pos) < 0.01:
                self.target_pos = np.array([goal_pos[0], goal_pos[1] - 0.06, 0.025])
                self.phase = 3

        if self.phase == 3:
            # Push the plate to the goal
            if np.linalg.norm(object1_pos - goal_pos) < 0.07:
                return np.array([0, 0, 0, 0])  # Success

        # Calculate action
        action = np.clip(10.0 * (self.target_pos - hand_pos), -1, 1)
        action[3] = -1.0  # Close the gripper

        return action

def make(task):
    return SawyerController()
